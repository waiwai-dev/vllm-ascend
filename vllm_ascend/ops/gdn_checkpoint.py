# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GDN checkpoint export from FP32 chunk-start recurrent states."""

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint

GDN_CHECKPOINT_ALIGNMENT = 64


def _supports_checkpoint_boundary_policy(config) -> bool:
    # Ascend's connector-specific split rules and legacy EAGLE block-drop
    # overrides can disagree with the upstream worker checkpoint planner.
    # Never advertise a cache page whose token boundary we cannot reproduce.
    import os as _os
    if config.kv_transfer_config is not None and _os.environ.get("VLLM_ASCEND_GDN_CKPT_ALLOW_KV_TRANSFER", "0") != "1":
        return False
    spec = config.speculative_config
    return spec is None or bool(getattr(config, "num_hash_lookahead_tokens", 0)) or not spec.use_eagle_block_drop()


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        config.cache_config.mamba_cache_mode != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once(
            "GDN internal prefill checkpoints use existing prefill scheduling with "
            "KV transfer or legacy EAGLE block dropping without lookahead hashes."
        )
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
    from vllm.v1.kv_cache_interface import MambaSpec

    if "num_prefill_checkpoint_blocks" not in MambaSpec.__dataclass_fields__:
        raise ValueError("GDN internal checkpoints require vLLM with PR #60050")
    layer._ascend_internal_checkpoint_enabled = True
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = GDN_CHECKPOINT_ALIGNMENT
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent FP32 snapshots.
        shape = (
            layer.vllm_config.scheduler_config.max_num_seqs,
            layer.num_v_heads // layer.tp_size,
            layer.head_v_dim,
            layer.head_k_dim,
        )
        # With ubatching excluded, layer export is ordered before the next
        # layer's recurrence on the worker stream. Share scratch, not KV state.
        context = getattr(layer.vllm_config.compilation_config, "static_forward_context", None) or {}
        for candidate in context.values():
            workspace = getattr(candidate, "_ascend_checkpoint_workspace", None)
            if (
                workspace is not None
                and getattr(candidate, "vllm_config", None) is layer.vllm_config
                and tuple(workspace.shape) == shape
                and workspace.dtype == torch.float32
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=torch.float32)


def _make_chunk_indices_host(lengths: list[int], chunk_size: int = 64) -> tuple[int, ...]:
    out: list[int] = []
    for seq_idx, length in enumerate(lengths):
        n_chunks = (length + chunk_size - 1) // chunk_size
        for c in range(n_chunks):
            out.append(seq_idx)
            out.append(c)
    return tuple(out)


def _call_fla_fused(fused_fwd, q, k, v, g, beta, initial_state, cu_seqlens_host: tuple[int, ...], lengths: list[int]):
    scale = k.shape[-1] ** -0.5
    head_first = tuple(x.transpose(1, 2) for x in (q, k, v))
    if all(x.is_contiguous() for x in head_first):
        q_in, k_in, v_in = head_first
        layout = "BNSD"
    else:
        q_in, k_in, v_in = (x.contiguous() for x in (q, k, v))
        layout = "BSND"
    g_in = g.to(torch.float32).contiguous()
    beta_in = beta.to(v_in.dtype).contiguous()
    init_in = initial_state.contiguous()
    chunk_indices = _make_chunk_indices_host(lengths, 64)
    output, final_state, *_ = fused_fwd(
        q_in,
        k_in,
        v_in,
        g_in,
        beta_in,
        initial_state=init_in,
        output_final_state=True,
        chunk_size=64,
        cu_seqlens=cu_seqlens_host,
        chunk_indices=chunk_indices,
        scale=scale,
        layout=layout,
        use_exp2=False,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=True,
    )
    return output, final_state


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

    fused_fwd = _get_fla_gdn_prefill_op()
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    prebuilt = metadata.non_spec_prefill_metadata.chunk

    if fused_fwd is None or prebuilt is None:
        # Fallback to Triton checkpoint kernel
        states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
        output, final_state = chunk_gated_delta_rule_checkpoint(
            q, k, v, g, beta, initial_state.transpose(-1, -2), cu_seqlens, prebuilt,
            states, None if checkpoint is None else checkpoint.checkpoint_offsets,
            checkpoint_state_dtype=layer.kv_cache[1].dtype,
        )
        if checkpoint is not None:
            layer._checkpoint_exporter.export(
                checkpoint, raw_qkv=raw_qkv, conv_state=layer.kv_cache[0].transpose(-1, -2),
                recurrent_checkpoint=states, recurrent_state=layer.kv_cache[1], cu_seqlens=cu_seqlens,
            )
        return output, final_state.transpose(-1, -2).contiguous()

    cu_host = list(prebuilt.cu_seqlens_host)
    B = len(cu_host) - 1
    lengths = [cu_host[i + 1] - cu_host[i] for i in range(B)]

    # Resolve checkpoint offsets on host ONCE per forward step and cache on checkpoint metadata
    offsets = None
    if checkpoint is not None:
        offsets = getattr(checkpoint, "_ascend_host_offsets", None)
        if offsets is None:
            offsets = [int(x) for x in checkpoint.checkpoint_offsets.detach().cpu().tolist()]
            try:
                object.__setattr__(checkpoint, "_ascend_host_offsets", offsets)
            except Exception:
                pass

    has_any_split = offsets is not None and any(0 < offsets[i] < lengths[i] for i in range(B))

    if not has_any_split:
        # Fast path: 1 single CANN fused ChunkFwdH call
        output, final_state = _call_fla_fused(
            fused_fwd, q, k, v, g, beta, initial_state, tuple(cu_host), lengths
        )
        if checkpoint is not None:
            # Export conv-only (or exact-end recurrent state) if any offset == length
            states = final_state.to(layer.kv_cache[1].dtype).contiguous()
            layer._checkpoint_exporter.export(
                checkpoint, raw_qkv=raw_qkv, conv_state=layer.kv_cache[0].transpose(-1, -2),
                recurrent_checkpoint=states, recurrent_state=layer.kv_cache[1], cu_seqlens=cu_seqlens,
            )
        return output, final_state.contiguous()

    if B == 1:
        # Ultra-fast single-request two-segment CANN fused ChunkFwdH (99% of Prefills!)
        off = offsets[0]
        T = lengths[0]
        out1, ckpt_state = _call_fla_fused(
            fused_fwd, q[:, :off], k[:, :off], v[:, :off], g[:, :off], beta[:, :off],
            initial_state, (0, off), [off],
        )
        out2, final_state = _call_fla_fused(
            fused_fwd, q[:, off:T], k[:, off:T], v[:, off:T], g[:, off:T], beta[:, off:T],
            ckpt_state, (0, T - off), [T - off],
        )
        output = torch.cat([out1, out2], dim=1)
        states = ckpt_state.to(layer.kv_cache[1].dtype).contiguous()
        layer._checkpoint_exporter.export(
            checkpoint, raw_qkv=raw_qkv, conv_state=layer.kv_cache[0].transpose(-1, -2),
            recurrent_checkpoint=states, recurrent_state=layer.kv_cache[1], cu_seqlens=cu_seqlens,
        )
        return output, final_state.contiguous()

    # General multi-request batch (B > 1) two-segment CANN fused ChunkFwdH
    seg1_lens = [offsets[i] if 0 < offsets[i] < lengths[i] else lengths[i] for i in range(B)]
    seg1_cu = [0]
    for l in seg1_lens:
        seg1_cu.append(seg1_cu[-1] + l)
    q1 = torch.cat([q[:, cu_host[i] : cu_host[i] + seg1_lens[i]] for i in range(B)], dim=1)
    k1 = torch.cat([k[:, cu_host[i] : cu_host[i] + seg1_lens[i]] for i in range(B)], dim=1)
    v1 = torch.cat([v[:, cu_host[i] : cu_host[i] + seg1_lens[i]] for i in range(B)], dim=1)
    g1 = torch.cat([g[:, cu_host[i] : cu_host[i] + seg1_lens[i]] for i in range(B)], dim=1)
    b1 = torch.cat([beta[:, cu_host[i] : cu_host[i] + seg1_lens[i]] for i in range(B)], dim=1)
    out1, mid_state = _call_fla_fused(fused_fwd, q1, k1, v1, g1, b1, initial_state, tuple(seg1_cu), seg1_lens)

    tail_ids = [i for i in range(B) if 0 < offsets[i] < lengths[i]]
    seg2_lens = [lengths[i] - offsets[i] for i in tail_ids]
    seg2_cu = [0]
    for l in seg2_lens:
        seg2_cu.append(seg2_cu[-1] + l)
    q2 = torch.cat([q[:, cu_host[i] + offsets[i] : cu_host[i + 1]] for i in tail_ids], dim=1)
    k2 = torch.cat([k[:, cu_host[i] + offsets[i] : cu_host[i + 1]] for i in tail_ids], dim=1)
    v2 = torch.cat([v[:, cu_host[i] + offsets[i] : cu_host[i + 1]] for i in tail_ids], dim=1)
    g2 = torch.cat([g[:, cu_host[i] + offsets[i] : cu_host[i + 1]] for i in tail_ids], dim=1)
    b2 = torch.cat([beta[:, cu_host[i] + offsets[i] : cu_host[i + 1]] for i in tail_ids], dim=1)
    tail_init = mid_state[tail_ids]
    out2, tail_final = _call_fla_fused(fused_fwd, q2, k2, v2, g2, b2, tail_init, tuple(seg2_cu), seg2_lens)

    output = torch.empty_like(v)
    tail_pos = {seq_i: idx for idx, seq_i in enumerate(tail_ids)}
    for i in range(B):
        s_i = cu_host[i]
        l1 = seg1_lens[i]
        output[:, s_i : s_i + l1] = out1[:, seg1_cu[i] : seg1_cu[i + 1]]
        if i in tail_pos:
            ti = tail_pos[i]
            output[:, s_i + l1 : cu_host[i + 1]] = out2[:, seg2_cu[ti] : seg2_cu[ti + 1]]

    final_state = mid_state.clone()
    final_state[tail_ids] = tail_final
    states = mid_state.to(layer.kv_cache[1].dtype).contiguous()
    layer._checkpoint_exporter.export(
        checkpoint, raw_qkv=raw_qkv, conv_state=layer.kv_cache[0].transpose(-1, -2),
        recurrent_checkpoint=states, recurrent_state=layer.kv_cache[1], cu_seqlens=cu_seqlens,
    )
    return output, final_state.contiguous()
