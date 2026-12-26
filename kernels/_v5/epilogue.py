"""Fused activations, output conversion and Split-K reduction."""

from __future__ import annotations

import math

from mica.dsl import Args, Builder, KernelDef, Val
from mica.ops import O

from .config import _VALID_EPILOGUES, _VALID_OUT_DTYPES


_LOG2E = math.log2(math.e)
_NEG_LOG2E = -_LOG2E
_GELU_K0 = math.sqrt(2.0 / math.pi)
_GELU_K1 = 0.044715
_GELU_TWO_LOG2E = 2.0 * _LOG2E


def _activation_consts(b: Builder, epilogue: str) -> dict[str, Val]:
    """Hoist FP32 activation constants once before the epilogue tile loop."""
    if epilogue == "bias_silu":
        return {"neg_log2e": b.V.f32(_NEG_LOG2E)}
    if epilogue == "bias_gelu":
        return {
            "k0": b.V.f32(_GELU_K0),
            "k1": b.V.f32(_GELU_K1),
            "two_l2e": b.V.f32(_GELU_TWO_LOG2E),
        }
    return {}


def _emit_activation(
    b: Builder,
    val: Val,
    epilogue: str,
    *,
    consts: dict[str, Val] | None = None,
) -> Val:
    """Apply fused activation (`bias_relu`, `bias_silu`, `bias_gelu`) in FP32."""
    if epilogue in ("none", "bias"):
        return val
    if epilogue == "bias_relu":
        out = b.V.f32()
        b.emit(O.v_max_f32(out, val, 0.0))
        return out
    if epilogue == "bias_silu":
        neg_log2e = consts["neg_log2e"] if consts and "neg_log2e" in consts else b.V.f32(_NEG_LOG2E)
        t = b.V.f32()
        b.emit(O.v_mul_f32(t, val, neg_log2e))
        e = b.V.f32()
        b.emit(O.v_exp_f32(e, t))
        denom = e + 1.0
        sig = b.V.f32()
        b.emit(O.v_rcp_f32(sig, denom))
        out = b.V.f32()
        b.emit(O.v_mul_f32(out, val, sig))
        return out
    if epilogue == "bias_gelu":
        # tanh GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        # tanh(z) = 1 - 2 * rcp(exp2(2 * log2(e) * z) + 1)
        x2 = b.V.f32()
        b.emit(O.v_mul_f32(x2, val, val))
        k1 = consts["k1"] if consts and "k1" in consts else b.V.f32(_GELU_K1)
        t1 = b.V.f32()
        b.emit(O.v_mul_f32(t1, k1, x2))
        t2 = t1 + 1.0
        t3 = b.V.f32()
        b.emit(O.v_mul_f32(t3, val, t2))
        k0 = consts["k0"] if consts and "k0" in consts else b.V.f32(_GELU_K0)
        z = b.V.f32()
        b.emit(O.v_mul_f32(z, k0, t3))
        two_l2e = consts["two_l2e"] if consts and "two_l2e" in consts else b.V.f32(_GELU_TWO_LOG2E)
        scaled = b.V.f32()
        b.emit(O.v_mul_f32(scaled, two_l2e, z))
        ez = b.V.f32()
        b.emit(O.v_exp_f32(ez, scaled))
        denom = ez + 1.0
        rcp_d = b.V.f32()
        b.emit(O.v_rcp_f32(rcp_d, denom))
        # 1 + tanh(z) = 2 - 2 * rcp(exp2(2z*log2e) + 1) -> 0.5 * x * (1 + tanh) = x * (1 - rcp)
        one_minus = b.V.f32()
        b.emit(O.v_sub_f32(one_minus, 1.0, rcp_d))
        out = b.V.f32()
        b.emit(O.v_mul_f32(out, val, one_minus))
        return out
    raise ValueError(f"unsupported epilogue {epilogue!r}")


def _f32_to_bf16_rne(
    b: Builder,
    val: Val,
    *,
    mask_abs: Val | None = None,
    exp_inf: Val | None = None,
) -> Val:
    """Round-to-nearest-even FP32 -> low 16 bits of BF16 (as u32), preserving quiet NaNs."""
    lsb = b.V.u32()
    b.emit(O.v_lshrrev_b32(lsb, 16, val))
    lsb_bit = b.V.u32()
    b.emit(O.v_and_b32(lsb_bit, 1, lsb))
    bias = b.V.u32()
    b.emit(O.v_add_u32(bias, 0x7FFF, lsb_bit))
    rounded = b.V.u32()
    b.emit(O.v_add_u32(rounded, val, bias))
    bf = b.V.u32()
    b.emit(O.v_lshrrev_b32(bf, 16, rounded))
    abs_bits = b.V.u32()
    b.emit(O.v_and_b32(abs_bits, mask_abs if mask_abs is not None else 0x7FFF_FFFF, val))
    qnan = b.V.u32()
    b.emit(O.v_or_b32(qnan, 0x0040, lsb))
    return b.select(abs_bits > (exp_inf if exp_inf is not None else 0x7F80_0000), qnan, bf)


def build_gemm_v5_splitk_reduce(
    *,
    epilogue: str = "none",
    out_dtype: str = "fp32",
    target: str = "gfx942",
    wgsize: int = 256,
) -> KernelDef:
    """Reduce `split_k` FP32 partial planes with optional fused bias/activation and BF16 output."""
    if epilogue not in _VALID_EPILOGUES:
        raise ValueError(f"epilogue must be in {_VALID_EPILOGUES}, got {epilogue!r}")
    if out_dtype not in _VALID_OUT_DTYPES:
        raise ValueError(f"out_dtype must be in {_VALID_OUT_DTYPES}, got {out_dtype!r}")
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must be a multiple of 64 in [64, 1024]")
    has_bias = epilogue != "none"
    if has_bias:
        args = Args(partials="ptr", bias="ptr", out="ptr", m="u32", n="u32", split_k="u32")
    else:
        args = Args(partials="ptr", out="ptr", m="u32", n="u32", split_k="u32")

    def body(b: Builder) -> None:
        if has_bias:
            partials_p, bias_p, out_p, m, n, split_k = b.load_args()
            b.wait(partials_p, bias_p, out_p, m, n, split_k)
        else:
            bias_p = None
            partials_p, out_p, m, n, split_k = b.load_args()
            b.wait(partials_p, out_p, m, n, split_k)

        assert b.wgid_x is not None
        mn = m * n
        plane_bytes = mn << 2
        total_p_bytes = plane_bytes * split_k
        rp = b.make_buffer_rsrc("rp", partials_p, total_p_bytes)
        out_shift = 1 if out_dtype == "bf16" else 2
        ro = b.make_buffer_rsrc("ro", out_p, mn << out_shift)
        rbias = b.make_buffer_rsrc("rbias", bias_p, n << 2) if has_bias else None

        idx = (b.wgid_x * wgsize) + b.tid_x
        with b.lanes(idx < mn, skip_if_empty=True):
            base_off = idx << 2
            acc = b.V.f32(0.0)
            s_off = b.s("s_off")
            b.emit(O.s_mov_b32(s_off, 0))
            left = b.s("sk_left")
            # s_cbranch_scc0 repeats until subtraction borrows, including the zero iteration.
            b.emit(O.s_sub_u32(left, split_k, 1))
            lbl = b.label(".L_v5_sk_red")
            v = b.V.f32()
            b.emit(O.buffer_load(v, base_off, rp, soffset=s_off))
            b.wait(v)
            b.emit(O.v_add_f32(acc, acc, v))
            b.emit(O.s_add_u32(s_off, s_off, plane_bytes))
            b.emit(O.s_sub_u32(left, left, 1))
            b.emit("s_cbranch_scc0", srcs=[lbl])

            if has_bias and rbias is not None:
                # Exact col = idx % n for all u32 idx < 2^30 and n >= 1:
                # fast bitmask for power-of-two n, else exact scalar (wgid_x * wgsize) % n
                # combined with exact tid_x % n (tid_x < wgsize <= 1024).
                col_mask = n - 1
                is_pow2_s = b.s("is_pow2")
                b.emit(O.s_and_b32(is_pow2_s, n, col_mask))
                col = b.V.u32()
                b.emit(O.v_and_b32(col, col_mask, idx))
                b.emit("s_cmp_eq_u32", srcs=[is_pow2_s, 0])
                b.emit("s_cbranch_scc1", srcs=[".L_bias_load"])

                base_idx = b.s("base_idx")
                b.emit(O.s_mul_i32(base_idx, b.wgid_x, wgsize))
                base_rem = b.s("base_rem")
                b.emit(O.s_mov_b32(base_rem, 0))
                bit_i = b.s("div_bit")
                b.emit(O.s_mov_b32(bit_i, 31))
                div_lbl = b.label(".L_base_mod")
                bit_val = b.s("div_bv")
                b.emit(O.s_lshr_b32(bit_val, base_idx, bit_i))
                b.emit(O.s_and_b32(bit_val, bit_val, 1))
                b.emit(O.s_lshl_b32(base_rem, base_rem, 1))
                b.emit(O.s_or_b32(base_rem, base_rem, bit_val))
                sub_rem = b.s("sub_rem")
                b.emit(O.s_sub_u32(sub_rem, base_rem, n))
                # s_sub_u32 sets SCC=1 on borrow (base_rem < n), SCC=0 otherwise.
                b.emit("s_cselect_b32", dsts=[base_rem], srcs=[base_rem, sub_rem])
                b.emit(O.s_sub_u32(bit_i, bit_i, 1))
                b.emit("s_cbranch_scc0", srcs=[div_lbl])

                tid_rem = b.V.u32()
                b.emit(O.v_mov_b32(tid_rem, b.tid_x))
                b.emit("s_cmp_ge_u32", srcs=[n, wgsize])
                b.emit("s_cbranch_scc1", srcs=[".L_tid_mod_done"])
                # Both tid_x < wgsize <= 1024 and n < 1024 are exact in FP32; +/-1 fixup is exact.
                n_f = b.V.f32()
                tid_f = b.V.f32()
                b.emit(O.v_cvt_f32_u32(n_f, n))
                b.emit(O.v_cvt_f32_u32(tid_f, b.tid_x))
                inv_n = b.V.f32()
                b.emit(O.v_rcp_f32(inv_n, n_f))
                qf = b.V.f32()
                b.emit(O.v_mul_f32(qf, tid_f, inv_n))
                q = b.V.u32()
                b.emit("v_cvt_u32_f32", dsts=[q], srcs=[qf])
                prod = b.V.u32()
                b.emit(O.v_mul_lo_u32(prod, q, n))
                b.emit("v_cmp_gt_u32", dsts=["vcc"], srcs=[prod, b.tid_x])
                q_dec = b.V.u32()
                b.emit(O.v_sub_u32(q_dec, q, 1))
                b.emit(O.v_cndmask_b32(q, q, q_dec, "vcc"))
                b.emit(O.v_mul_lo_u32(prod, q, n))
                b.emit(O.v_sub_u32(tid_rem, b.tid_x, prod))
                b.emit("v_cmp_ge_u32", dsts=["vcc"], srcs=[tid_rem, n])
                tr_sub = b.V.u32()
                b.emit(O.v_sub_u32(tr_sub, tid_rem, n))
                b.emit(O.v_cndmask_b32(tid_rem, tid_rem, tr_sub, "vcc"))

                b.label(".L_tid_mod_done")
                b.emit(O.v_add_u32(col, base_rem, tid_rem))
                b.emit("v_cmp_ge_u32", dsts=["vcc"], srcs=[col, n])
                col_sub = b.V.u32()
                b.emit(O.v_sub_u32(col_sub, col, n))
                b.emit(O.v_cndmask_b32(col, col, col_sub, "vcc"))

                b.label(".L_bias_load")
                bv = b.V.f32()
                b.emit(O.buffer_load(bv, col << 2, rbias))
                b.wait(bv)
                b.emit(O.v_add_f32(acc, acc, bv))

            acc = _emit_activation(b, acc, epilogue)
            if out_dtype == "bf16":
                lo_bf = _f32_to_bf16_rne(b, acc)
                partner = b.V.u32()
                b.emit(O.v_xor_b32(partner, 1, b.tid_x))
                partner_addr = b.V.u32()
                b.emit(O.v_lshlrev_b32(partner_addr, 2, partner))
                hi_bf = b.V.u32()
                b.emit(O.ds_bpermute_b32(hi_bf, partner_addr, lo_bf))
                b.wait_queue("lgkmcnt", 0)
                hi_sh = b.V.u32()
                b.emit(O.v_lshlrev_b32(hi_sh, 16, hi_bf))
                packed = b.V.u32()
                b.emit(O.v_or_b32(packed, lo_bf, hi_sh))
                even = b.V.u32()
                b.emit(O.v_and_b32(even, 1, b.tid_x))
                with b.lanes(even.eq(0), skip_if_empty=False):
                    b.emit(O.buffer_store(packed, idx << 1, ro))
            else:
                b.emit(O.buffer_store(acc, base_off, ro))
            b.wait_queue("vmcnt", 0)
        b.endpgm()

    parts = ["gemm_v5_splitk_reduce"]
    if epilogue != "none":
        parts.append(epilogue)
    if out_dtype != "fp32":
        parts.append(out_dtype)
    return KernelDef("_".join(parts), args, body, wgsize=wgsize, target=target)
