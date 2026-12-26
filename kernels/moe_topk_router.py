"""Wave64 MoE softmax + deterministic top-k router (num_experts <= 64)."""

from __future__ import annotations

import math

from mica.dsl import Args, Builder, KernelDef
from mica.ops import O
from mica.primitives import wave_reduce_max, wave_reduce_sum

_LOG2E = math.log2(math.e)


def moe_router_grid(tokens: int, num_experts: int, *, top_k: int | None = None) -> tuple[int, int, int]:
    """One Wave64 per token. Require `1 <= num_experts <= 64` and `top_k <= num_experts`."""
    if tokens <= 0 or not 1 <= num_experts <= 64:
        raise ValueError("moe_topk_router requires positive tokens and 1 <= num_experts <= 64")
    if top_k is not None and not 1 <= top_k <= num_experts:
        raise ValueError(f"top_k ({top_k}) must be in [1, num_experts={num_experts}]")
    if tokens > 65535:
        raise ValueError("tokens exceeds 16-bit grid X limit")
    return tokens, 1, 1


def build_moe_topk_router(
    *,
    target: str = "gfx942",
    top_k: int = 2,
    renormalize: bool = True,
) -> KernelDef:
    """Build native `moe_topk_router_f32` selecting lowest-index winner on ties."""
    if not 1 <= top_k <= 8:
        raise ValueError("top_k must be in [1, 8]")
    args = Args(
        logits="ptr",
        weights="ptr",
        ids="ptr",
        tokens="u32",
        num_experts="u32",
    )

    def body(b: Builder) -> None:
        logits_p, weights_p, ids_p, _tokens, num_experts = b.load_args()
        assert b.wgid_x is not None

        def ptr_add_64(tag: str, ptr, row_idx, pitch):
            lo, hi = b.s(f"{tag}_lo"), b.s(f"{tag}_hi")
            base = b.s(f"{tag}_base", dwords=2, align=2)
            b.emit(O.s_mul_i32(lo, row_idx, pitch))
            b.emit(O.s_mul_hi_u32(hi, row_idx, pitch))
            b.emit(O.s_add_u32(base.slice(0, 1), ptr.slice(0, 1), lo))
            b.emit(O.s_addc_u32(base.slice(1, 1), ptr.slice(1, 1), hi))
            return base

        row_bytes = num_experts << 2
        rl = b.make_buffer_rsrc("rl", ptr_add_64("lg", logits_p, b.wgid_x, row_bytes), row_bytes)
        rw = b.make_buffer_rsrc("rw", ptr_add_64("wt", weights_p, b.wgid_x, top_k * 4), top_k * 4)
        ri = b.make_buffer_rsrc("ri", ptr_add_64("id", ids_p, b.wgid_x, top_k * 4), top_k * 4)

        lane = b.tid_x
        neg_inf = b.V.f32(float("-inf"))
        neg_two = b.V.f32(-2.0)
        x = b.V.f32(neg_inf)
        with b.lanes(lane < num_experts, skip_if_empty=False):
            b.emit(O.buffer_load(x, lane << 2, rl))
            b.wait(x)

        m = wave_reduce_max(b, x)
        log2e = b.V.f32(_LOG2E)
        shifted = b.V.f32()
        b.emit(O.v_sub_f32(shifted, x, m))
        b.emit(O.v_mul_f32(shifted, shifted, log2e))
        exp_x = b.V.f32(0.0)
        with b.lanes(lane < num_experts, skip_if_empty=False):
            b.emit(O.v_exp_f32(exp_x, shifted))

        denom = wave_reduce_sum(b, exp_x)
        inv_denom = b.V.f32()
        b.emit(O.v_rcp_f32(inv_denom, denom))
        # Inactive and already-picked lanes stay at -2.0; active lanes clamp NaN/neg to >= 0.0
        # so an inactive lane can never beat an active expert ID even on NaN/underflow logits.
        cur_probs = b.V.f32(-2.0)
        with b.lanes(lane < num_experts, skip_if_empty=False):
            b.emit(O.v_mul_f32(cur_probs, exp_x, inv_denom))
            b.emit(O.v_max_f32(cur_probs, cur_probs, 0.0))

        # Iteratively pick highest probability; break ties toward the lowest expert index.
        chosen_w = [b.s(f"cw_{k}") for k in range(top_k)]
        chosen_id = [b.s(f"cid_{k}") for k in range(top_k)]
        w_sum = b.V.f32(0.0)
        for k in range(top_k):
            best_v = wave_reduce_max(b, cur_probs)
            win_id = b.s(f"win_id_{k}")
            with b.lanes(cur_probs.eq(best_v), skip_if_empty=False):
                b.emit(O.v_readfirstlane_b32(win_id, lane))
            clamped_w = b.V.f32()
            b.emit(O.v_max_f32(clamped_w, best_v, 0.0))
            win_val = b.s(f"win_val_{k}")
            b.emit(O.v_readfirstlane_b32(win_val, clamped_w))
            b.emit(O.s_mov_b32(chosen_w[k], win_val))
            b.emit(O.s_mov_b32(chosen_id[k], win_id))
            if renormalize:
                b.emit(O.v_add_f32(w_sum, w_sum, clamped_w))
            # Mask selected expert so the next iteration picks the runner-up.
            with b.lanes(lane.eq(win_id), skip_if_empty=False):
                b.emit(O.v_mov_b32(cur_probs, neg_two))

        inv_wsum = b.V.f32(1.0)
        if renormalize:
            b.emit(O.v_rcp_f32(inv_wsum, w_sum))
            inv_wsum = b.select(w_sum > 0.0, inv_wsum, 0.0)

        with b.lanes(lane.eq(0), skip_if_empty=True):
            zero_off = b.V.u32(0)
            for k in range(top_k):
                wv = b.V.f32()
                b.emit(O.v_mov_b32(wv, chosen_w[k]))
                if renormalize:
                    b.emit(O.v_mul_f32(wv, wv, inv_wsum))
                iv = b.V.u32()
                b.emit(O.v_mov_b32(iv, chosen_id[k]))
                b.emit(O.buffer_store(wv, zero_off, rw, offset=k * 4))
                b.emit(O.buffer_store(iv, zero_off, ri, offset=k * 4))
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("moe_topk_router_f32", args, body, wgsize=64, target=target)
