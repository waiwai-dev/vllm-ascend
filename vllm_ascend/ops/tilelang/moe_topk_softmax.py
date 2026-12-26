# SPDX-License-Identifier: Apache-2.0
"""TileLang-Ascend MoE TopK + Softmax Renorm kernel for Ascend 910C.

Fuses BF16->FP32 cast (in UB), hardware T.tile.topk over N experts, and
exact Top-K Softmax renormalization (mathematically identical to
renorm(topk(softmax(x))) since exp is monotonic and the global denominator
cancels), replacing CANN Cast + npu_moe_gating_top_k across all MoE layers.
"""

import os
import torch
import torch_npu
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

_TILELANG_AVAILABLE = False
try:
    import tilelang
    import tilelang.language as T

    _TILELANG_AVAILABLE = True
except Exception:
    tilelang = None
    T = None

_KERNEL_CACHE = {}


def is_tilelang_moe_topk_enabled() -> bool:
    if not _TILELANG_AVAILABLE:
        return False
    return os.environ.get("VLLM_ASCEND_TILELANG_MOE_TOPK", "0") == "1"


def _get_or_compile_kernel(M: int, N: int, top_k: int, is_bf16: bool):
    key = (M, N, top_k, is_bf16)
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn

    num_blocks = min(24, (M + 1) // 2)
    if num_blocks < 1:
        num_blocks = 1
    total_vec = num_blocks * 2
    rows_per_vec = (M + total_vec - 1) // total_vec
    aligned_topk = ((top_k + 7) // 8) * 8
    dst_elems = max(32, 2 * aligned_topk)
    io_dtype = "bfloat16" if is_bf16 else "float32"

    if is_bf16:
        @tilelang.jit()
        def _build():
            @T.prim_func
            def main(
                Logits: T.Tensor((M, N), "bfloat16"),
                Out_w: T.Tensor((M, top_k), "float32"),
                Out_idx: T.Tensor((M, top_k), "int32"),
            ):
                with T.Kernel(num_blocks, is_npu=True) as (cid, vid):
                    bf16_ub = T.alloc_ub((N,), "bfloat16")
                    logits_ub = T.alloc_ub((N,), "float32")
                    topk_dst_ub = T.alloc_ub((dst_elems,), "float32")
                    vals_ub = T.alloc_ub((aligned_topk,), "float32")
                    idxs_f32_ub = T.alloc_ub((aligned_topk,), "float32")
                    idxs_i32_ub = T.alloc_ub((aligned_topk,), "int32")
                    sum_ub = T.alloc_ub((8,), "float32")

                    with T.Scope("V"):
                        v_id = cid * 2 + vid
                        for r in T.serial(rows_per_vec):
                            row = v_id + r * total_vec
                            if row < M:
                                T.copy(Logits[row, 0:N], bf16_ub)
                                T.barrier_all()
                                T.copy(bf16_ub, logits_ub)
                                T.pipe_barrier("V")
                                T.tile.topk(topk_dst_ub, logits_ub, top_k, N)
                                T.pipe_barrier("V")
                                T.tile.gather_mask(vals_ub, topk_dst_ub, "P0101")
                                T.tile.gather_mask(idxs_f32_ub, topk_dst_ub, "P1010")
                                T.pipe_barrier("V")
                                T.tile.cast(idxs_i32_ub, idxs_f32_ub, "CAST_ROUND", top_k)
                                T.barrier_all()
                                max_v = vals_ub[0]
                                T.tile.sub(vals_ub, vals_ub, max_v)
                                T.pipe_barrier("V")
                                T.tile.exp(vals_ub, vals_ub)
                                T.barrier_all()
                                sum_ub[0] = T.float32(0.0)
                                for j in T.serial(top_k):
                                    sum_ub[0] = sum_ub[0] + vals_ub[j]
                                inv_sum = T.float32(1.0) / sum_ub[0]
                                T.barrier_all()
                                T.tile.mul(vals_ub, vals_ub, inv_sum)
                                T.barrier_all()
                                T.copy(vals_ub[0:top_k], Out_w[row, 0:top_k])
                                T.copy(idxs_i32_ub[0:top_k], Out_idx[row, 0:top_k])

            return main
    else:
        @tilelang.jit()
        def _build():
            @T.prim_func
            def main(
                Logits: T.Tensor((M, N), "float32"),
                Out_w: T.Tensor((M, top_k), "float32"),
                Out_idx: T.Tensor((M, top_k), "int32"),
            ):
                with T.Kernel(num_blocks, is_npu=True) as (cid, vid):
                    logits_ub = T.alloc_ub((N,), "float32")
                    topk_dst_ub = T.alloc_ub((dst_elems,), "float32")
                    vals_ub = T.alloc_ub((aligned_topk,), "float32")
                    idxs_f32_ub = T.alloc_ub((aligned_topk,), "float32")
                    idxs_i32_ub = T.alloc_ub((aligned_topk,), "int32")
                    sum_ub = T.alloc_ub((8,), "float32")

                    with T.Scope("V"):
                        v_id = cid * 2 + vid
                        for r in T.serial(rows_per_vec):
                            row = v_id + r * total_vec
                            if row < M:
                                T.copy(Logits[row, 0:N], logits_ub)
                                T.barrier_all()
                                T.tile.topk(topk_dst_ub, logits_ub, top_k, N)
                                T.pipe_barrier("V")
                                T.tile.gather_mask(vals_ub, topk_dst_ub, "P0101")
                                T.tile.gather_mask(idxs_f32_ub, topk_dst_ub, "P1010")
                                T.pipe_barrier("V")
                                T.tile.cast(idxs_i32_ub, idxs_f32_ub, "CAST_ROUND", top_k)
                                T.barrier_all()
                                max_v = vals_ub[0]
                                T.tile.sub(vals_ub, vals_ub, max_v)
                                T.pipe_barrier("V")
                                T.tile.exp(vals_ub, vals_ub)
                                T.barrier_all()
                                sum_ub[0] = T.float32(0.0)
                                for j in T.serial(top_k):
                                    sum_ub[0] = sum_ub[0] + vals_ub[j]
                                inv_sum = T.float32(1.0) / sum_ub[0]
                                T.barrier_all()
                                T.tile.mul(vals_ub, vals_ub, inv_sum)
                                T.barrier_all()
                                T.copy(vals_ub[0:top_k], Out_w[row, 0:top_k])
                                T.copy(idxs_i32_ub[0:top_k], Out_idx[row, 0:top_k])

            return main

    fn = _build()
    _KERNEL_CACHE[key] = fn
    logger.info_once(
        "MoE router is using TileLang-Ascend TopK+Softmax kernel (M=%d, N=%d, top_k=%d, dtype=%s).",
        M,
        N,
        top_k,
        io_dtype,
    )
    return fn


def _tilelang_moe_topk_softmax_impl(
    router_logits: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = int(router_logits.shape[0]), int(router_logits.shape[1])
    if (
        1 <= M <= 256
        and N % 32 == 0
        and top_k <= 16
        and router_logits.dtype in (torch.bfloat16, torch.float32)
    ):
        is_bf16 = router_logits.dtype == torch.bfloat16
        out_w = torch.empty((M, top_k), dtype=torch.float32, device=router_logits.device)
        out_idx = torch.empty((M, top_k), dtype=torch.int32, device=router_logits.device)
        fn = _get_or_compile_kernel(M, N, top_k, is_bf16)
        fn(router_logits.contiguous(), out_w, out_idx)
        if is_bf16:
            out_w = out_w.to(torch.bfloat16)
        return out_w, out_idx

    topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k(
        router_logits,
        k=top_k,
        k_group=1,
        group_count=1,
        group_select_mode=1,
        renorm=1,
        norm_type=0,
        out_flag=False,
        routed_scaling_factor=1.0,
        eps=1e-20,
        bias=None,
    )
    return topk_weights, topk_ids


def _tilelang_moe_topk_softmax_fake(
    router_logits: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = router_logits.shape[0]
    return (
        torch.empty((M, top_k), dtype=router_logits.dtype, device=router_logits.device),
        torch.empty((M, top_k), dtype=torch.int32, device=router_logits.device),
    )


direct_register_custom_op(
    op_name="tilelang_moe_topk_softmax",
    op_func=_tilelang_moe_topk_softmax_impl,
    mutates_args=[],
    fake_impl=_tilelang_moe_topk_softmax_fake,
)


def run_tilelang_moe_topk_softmax(
    router_logits: torch.Tensor,
    top_k: int,
    topk_group: int,
    num_expert_group: int,
    renorm: int,
    norm_type: int,
    routed_scaling_factor: float,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Emit TileLang TopK+Softmax custom op when enabled and eligible."""
    if not is_tilelang_moe_topk_enabled():
        return None
    if (
        router_logits.ndim != 2
        or router_logits.dtype not in (torch.bfloat16, torch.float32)
        or topk_group != 1
        or num_expert_group != 1
        or renorm != 1
        or norm_type != 0
        or routed_scaling_factor != 1.0
        or bias is not None
        or top_k > 16
    ):
        return None
    return torch.ops.vllm.tilelang_moe_topk_softmax(router_logits, int(top_k))
