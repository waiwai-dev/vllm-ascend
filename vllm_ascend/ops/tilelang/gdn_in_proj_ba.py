# SPDX-License-Identifier: Apache-2.0
"""TileLang-Ascend CV-fused GDN in_proj_ba kernel for Ascend 910C.

Fuses the BF16 GEMM (hidden_states @ W_ba^T) on Cube cores (with num_stages=2
L1 pipelining) with Vector-core split/cast into 32B-aligned B/A outputs,
registered as a vLLM custom op for seamless torch.compile / NPUGraph capture.
"""


import os
import torch
import torch.nn.functional as F
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

_TILELANG_AVAILABLE = False
try:
    import tilelang
    import tilelang.language as T

    _TILELANG_AVAILABLE = True
except Exception:
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]

_KERNEL_CACHE: dict[tuple[int, int], object] = {}
_WORKSPACE_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def is_tilelang_gdn_ba_enabled() -> bool:
    if not _TILELANG_AVAILABLE:
        return False
    return os.environ.get("VLLM_ASCEND_TILELANG_GDN_BA", "0") == "1"


def _get_or_compile_kernel(M: int, K: int):
    key = (M, K)
    fn = _KERNEL_CACHE.get(key)
    if fn is not None:
        return fn

    block_M = 16
    K_L1 = 256
    num_blocks = M // block_M
    sub_M = block_M // 2
    loop_k = K // K_L1

    @tilelang.jit()
    def _build():
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "bfloat16"),
            W_ba: T.Tensor((K, 64), "bfloat16"),
            ws: T.Tensor((num_blocks, block_M, 64), "float32"),
            B_pad: T.Tensor((M, 32), "bfloat16"),
            A_pad: T.Tensor((M, 32), "bfloat16"),
        ):
            with T.Kernel(num_blocks, is_npu=True) as (cid, vid):
                X_L1 = T.alloc_L1((block_M, K_L1), "bfloat16")
                W_L1 = T.alloc_L1((K_L1, 64), "bfloat16")
                C_L0 = T.alloc_L0C((block_M, 64), "float32")
                b_f32 = T.alloc_ub((sub_M, 32), "float32")
                a_f32 = T.alloc_ub((sub_M, 32), "float32")
                b_bf16 = T.alloc_ub((sub_M, 32), "bfloat16")
                a_bf16 = T.alloc_ub((sub_M, 32), "bfloat16")

                with T.Scope("C"):
                    for k in T.Pipelined(loop_k, num_stages=2):
                        T.copy(X[cid * block_M, k * K_L1], X_L1)
                        T.copy(W_ba[k * K_L1, 0], W_L1)
                        T.barrier_all()
                        T.gemm_v0(X_L1, W_L1, C_L0, init=(k == 0))
                        T.barrier_all()
                    T.copy(C_L0, ws[cid, 0, 0])
                    T.barrier_all()
                    T.set_cross_flag("FIX", 0)

                with T.Scope("V"):
                    T.wait_cross_flag(0)
                    T.copy(ws[cid, vid * sub_M, 0], b_f32)
                    T.copy(ws[cid, vid * sub_M, 32], a_f32)
                    T.barrier_all()
                    T.copy(b_f32, b_bf16)
                    T.copy(a_f32, a_bf16)
                    T.barrier_all()
                    T.copy(b_bf16, B_pad[cid * block_M + vid * sub_M, 0])
                    T.copy(a_bf16, A_pad[cid * block_M + vid * sub_M, 0])

        return main

    fn = _build()
    _KERNEL_CACHE[key] = fn
    logger.info_once("GDN in_proj_ba is using TileLang-Ascend CV fused kernel (M=%d, K=%d).", M, K)
    return fn


def _tilelang_gdn_in_proj_ba_impl(
    x: torch.Tensor,
    w_raw: torch.Tensor,
    w_ba_pad: torch.Tensor,
    H: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = int(x.shape[0]), int(x.shape[1])
    if 16 <= M <= 256 and M % 16 == 0 and K % 256 == 0 and x.dtype == torch.bfloat16:
        num_blocks = M // 16
        ws_key = (x.device, num_blocks)
        ws = _WORKSPACE_CACHE.get(ws_key)
        if ws is None:
            ws = torch.empty((num_blocks, 16, 64), dtype=torch.float32, device=x.device)
            _WORKSPACE_CACHE[ws_key] = ws
        b_pad = torch.empty((M, 32), dtype=x.dtype, device=x.device)
        a_pad = torch.empty((M, 32), dtype=x.dtype, device=x.device)
        fn = _get_or_compile_kernel(M, K)
        fn(x.contiguous(), w_ba_pad, ws, b_pad, a_pad)
        return b_pad[:, :H].contiguous(), a_pad[:, :H].contiguous()

    # Prefill or non-16-aligned decode sizes fall back to native BF16 linear.
    ba = F.linear(x, w_raw)
    b, a = ba.chunk(2, dim=-1)
    return b.contiguous(), a.contiguous()


def _tilelang_gdn_in_proj_ba_fake(
    x: torch.Tensor,
    w_raw: torch.Tensor,
    w_ba_pad: torch.Tensor,
    H: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    return (
        torch.empty((M, H), dtype=x.dtype, device=x.device),
        torch.empty((M, H), dtype=x.dtype, device=x.device),
    )


direct_register_custom_op(
    op_name="tilelang_gdn_in_proj_ba",
    op_func=_tilelang_gdn_in_proj_ba_impl,
    mutates_args=[],
    fake_impl=_tilelang_gdn_in_proj_ba_fake,
)


def prepare_tilelang_ba_weight(in_proj_ba: torch.nn.Module) -> torch.Tensor | None:
    """Pack [2*H, K] BF16 in_proj_ba weight into [K, 64] padded BF16 layout."""
    if getattr(in_proj_ba, "bias", None) is not None:
        return None
    w = getattr(in_proj_ba, "weight", None)
    if w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
        return None
    out_dim, K = int(w.shape[0]), int(w.shape[1])
    if out_dim % 2 != 0 or K % 256 != 0:
        return None
    H = out_dim // 2
    if H > 32:
        return None
    w_nd = w
    try:
        import torch_npu
        if torch_npu.get_npu_format(w) != 2:
            w_nd = torch_npu.npu_format_cast(w, 2)
    except Exception:
        pass
    w_pad = torch.zeros((K, 64), dtype=torch.bfloat16, device=w_nd.device)
    w_pad[:, :H] = w_nd[:H].t()
    w_pad[:, 32 : 32 + H] = w_nd[H:].t()
    return w_pad.contiguous()


def run_tilelang_gdn_in_proj_ba(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Emit TileLang CV fused in_proj_ba custom op into the graph when enabled.

    Runtime M-based dispatch (16 <= M <= 256 and M % 16 == 0 -> TileLang CV,
    otherwise native F.linear) lives inside the custom op so torch.compile
    tracing with symbolic/prefill M still captures the op for decode NPUGraphs.
    """
    if not is_tilelang_gdn_ba_enabled():
        return None
    if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16:
        return None
    if getattr(layer, "disable_tp_for_ba_proj", False):
        logger.info_once("TileLang GDN in_proj_ba skipped: disable_tp_for_ba_proj=True")
        return None
    w_pad = getattr(layer, "_tl_ba_weight_pad", None)
    if w_pad is None:
        w_pad = prepare_tilelang_ba_weight(layer.in_proj_ba)
        if w_pad is None:
            w = getattr(layer.in_proj_ba, "weight", None)
            logger.info_once(
                "TileLang GDN in_proj_ba skipped: incompatible weight (shape=%s, dtype=%s, bias=%s)",
                tuple(w.shape) if w is not None else None,
                w.dtype if w is not None else None,
                getattr(layer.in_proj_ba, "bias", None) is not None,
            )
            return None
        layer._tl_ba_weight_pad = w_pad
    w_raw = layer.in_proj_ba.weight
    H = int(w_raw.shape[0]) // 2
    return torch.ops.vllm.tilelang_gdn_in_proj_ba(hidden_states, w_raw, w_pad, H)
