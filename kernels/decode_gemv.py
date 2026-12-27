"""Contiguous FP32 or BF16 decode projection Y[M,N] = X[M,K] @ W[N,K].T."""

from __future__ import annotations

from mica.primitives import wave_reduce_sum_dpp
from mica.dsl import Args, Builder, KernelDef, cdiv


def _check_schedule(wgsize: int, unroll: int) -> None:
    if not 64 <= wgsize <= 1024 or wgsize % 64:
        raise ValueError("wgsize must contain 1 to 16 complete wave64s")
    if not 1 <= unroll <= 8:
        raise ValueError("unroll must be in [1, 8]")


def _input_bytes(dtype: str) -> int:
    if dtype not in ("fp32", "bf16", "bf16x2"):
        raise ValueError("decode dtype must be fp32, bf16 or bf16x2")
    return 2 if dtype != "fp32" else 4


def decode_grid(
    m: int, n: int, k: int, *, wgsize: int = 256, unroll: int = 4, dtype: str = "fp32",
) -> tuple[int, int, int]:
    """Validate grid and 32-bit row offsets, including inactive lanes in the last iteration."""
    _check_schedule(wgsize, unroll)
    if dtype == "bf16x2" and k % 2:
        raise ValueError("packed BF16 requires even K")
    step = wgsize * unroll * (2 if dtype == "bf16x2" else 1)
    width = _input_bytes(dtype)
    if not 1 <= m <= 65535 or not 0 < n < 1 << 30 or not 0 < k * width < 1 << 32:
        raise ValueError("require positive dimensions, M <= 65535 and rows smaller than 4 GiB")
    if cdiv(k, step) * step * width > 1 << 32 or n * wgsize >= 1 << 32:
        raise ValueError("padded row offsets or grid X thread count exceed 32 bits")
    return n, m, 1


def build_decode_gemv(
    *, target: str = "gfx942", wgsize: int = 256, unroll: int = 4,
    eager_wait: bool = False, dtype: str = "fp32",
) -> KernelDef:
    """Use row_bytes=2*K for both BF16 modes. bf16x2 requires even K and reassociates sums."""
    _check_schedule(wgsize, unroll)
    packed = dtype == "bf16x2"
    width = _input_bytes(dtype) * (2 if packed else 1)
    args = Args(x="ptr", w="ptr", y="ptr", n="u32", row_bytes="u32")

    def body(b: Builder) -> None:
        x, w, y, n, stride = (b.load_arg(name) for name in ("x", "w", "y", "n", "row_bytes"))
        b.wait(x, w, y, n, stride)
        assert b.wgid_x is not None and b.wgid_y is not None

        def row_base(name, ptr, index, pitch):
            lo, hi = b.s(name + "_lo"), b.s(name + "_hi")
            base = b.s(name + "_base", dwords=2, align=2)
            b.emit("s_mul_i32", dsts=[lo], srcs=[index, pitch])
            b.emit("s_mul_hi_u32", dsts=[hi], srcs=[index, pitch])
            b.emit("s_add_u32", dsts=[base.slice(0, 1)], srcs=[ptr.slice(0, 1), lo])
            b.emit("s_addc_u32", dsts=[base.slice(1, 1)], srcs=[ptr.slice(1, 1), hi])
            return base

        rx = b.make_buffer_rsrc("rx", row_base("x_row", x, b.wgid_y, stride), stride)
        rw = b.make_buffer_rsrc("rw", row_base("w_row", w, b.wgid_x, stride), stride)
        pitch = b.s("pitch")
        b.emit("s_lshl_b32", dsts=[pitch], srcs=[n, 2])
        out = row_base("y_row", y, b.wgid_y, pitch)
        col = b.s("col")
        b.emit("s_lshl_b32", dsts=[col], srcs=[b.wgid_x, 2])
        lo, hi = out.slice(0, 1), out.slice(1, 1)
        b.emit("s_add_u32", dsts=[lo], srcs=[lo, col])
        b.emit("s_addc_u32", dsts=[hi], srcs=[hi, 0])
        # With a four-byte window only tid 0 can store to this scalar.
        ry = b.make_buffer_rsrc("ry", out, 4)

        slot, addr, acc = b.v("slot"), b.v("addr"), b.v("acc")
        b.emit("v_lshlrev_b32", dsts=[slot], srcs=[2, b.tid_x])
        if width == 2:
            b.emit("v_lshlrev_b32", dsts=[addr], srcs=[1, b.tid_x])
        else:
            b.emit("v_mov_b32", dsts=[addr], srcs=[slot])
        b.emit("v_mov_b32", dsts=[acc], srcs=[0])
        left = b.s("left")
        b.emit("s_sub_u32", dsts=[left], srcs=[stride, 1])
        loop = b.label(".L_stream_k")
        # Packed loads require full pairs. The descriptor suppresses whole inactive lanes.
        pairs = []
        for i in range(unroll):
            vx, vw = b.v(f"x{i}"), b.v(f"w{i}")
            if width == 2:
                b.emit("buffer_load_ushort", dsts=[vx], srcs=[addr, rx, 0], mods=[{"Flag": "offen"}])
                b.emit("buffer_load_ushort", dsts=[vw], srcs=[addr, rw, 0],
                       mods=[{"Flag": "offen"}, {"Flag": "nt"}])
            else:
                b.buffer_load(vx, addr, rx)
                b.buffer_load(vw, addr, rw, nt=True)
            b.emit("v_add_u32", dsts=[addr], srcs=[wgsize * width, addr])
            pairs.append((vx, vw))
        if eager_wait:
            b.wait(*(v for pair in pairs for v in pair))
        for i, (vx, vw) in enumerate(pairs):
            if not eager_wait:
                b.wait(vx, vw)
            if packed:
                if target == "gfx950":
                    b.emit("v_dot2_f32_bf16", dsts=[acc], srcs=[vx, vw, acc])
                else:
                    # CDNA 3 has no BF16 dot2. Expand each half before FP32 arithmetic.
                    a, wgt, prod = b.V.f32(), b.V.f32(), b.V.f32()
                    for op, mask in (("v_lshlrev_b32", 16), ("v_and_b32", 0xffff0000)):
                        b.emit(op, dsts=[a], srcs=[mask, vx])
                        b.emit(op, dsts=[wgt], srcs=[mask, vw])
                        b.emit("v_mul_f32", dsts=[prod], srcs=[a, wgt])
                        b.emit("v_add_f32", dsts=[acc], srcs=[acc, prod])
                continue
            if width == 2:
                for v in (vx, vw):
                    b.emit("v_lshlrev_b32", dsts=[v], srcs=[16, v])
            prod = b.v(f"prod{i}")
            b.emit("v_mul_f32", dsts=[prod], srcs=[vx, vw])
            b.emit("v_add_f32", dsts=[acc], srcs=[acc, prod])
        b.emit("s_sub_u32", dsts=[left], srcs=[left, wgsize * unroll * width])
        b.emit("s_cbranch_scc0", srcs=[loop])

        if packed:
            acc = wave_reduce_sum_dpp(b, acc)
        else:
            for distance in (32, 16, 8, 4, 2, 1):
                peer, value = b.v(f"peer{distance}"), b.v(f"value{distance}")
                b.emit("v_xor_b32", dsts=[peer], srcs=[distance * 4, slot])
                b.emit("ds_bpermute_b32", dsts=[value], srcs=[peer, acc])
                b.wait(value)
                b.emit("v_add_f32", dsts=[acc], srcs=[acc, value])

        if wgsize > 64:
            # Each wave writes disjoint slots. Broadcast its first lane to
            # the workgroup and combine wave sums in increasing wave order.
            shared = b.alloc_lds("wave_sums", wgsize * 4)
            b.ds_write(slot, acc, shared, bytes_width=4)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
            zero = b.v("zero")
            b.emit("v_mov_b32", dsts=[zero], srcs=[0])
            for wave in range(wgsize // 64):
                partial = b.v(f"wave{wave}")
                b.ds_read(partial, zero, shared, bytes_width=4, offset=wave * 256)
                b.wait(partial)
                if wave == 0:
                    acc = partial
                else:
                    b.emit("v_add_f32", dsts=[acc], srcs=[acc, partial])
        b.buffer_store(acc, slot, ry)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    name = "decode_gemv_stream_bf16" if width == 2 else "decode_gemv_stream"
    if packed:
        name = "decode_gemv_stream_bf16x2"
    return KernelDef(name, args, body, wgsize=wgsize, target=target,
                     workgroup_ids=(True, True, False))
