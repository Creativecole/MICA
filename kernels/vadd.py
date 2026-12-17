"""Vector addition smoke kernel (`z[i] = x[i] + y[i]`) for ABI, waitcnt, and ELF64 validation."""

from __future__ import annotations

from cdna_kit.dsl import Args, Builder, KernelDef


def build_vadd(*, target: str = "gfx942", wgsize: int = 256) -> KernelDef:
    """Builds a minimal `vadd` kernel using explicit buffer descriptors and `b.wait(...)`."""
    args = Args(x="ptr", y="ptr", z="ptr", n="u32")

    def body(b: Builder) -> None:
        x_ptr = b.load_arg("x")
        y_ptr = b.load_arg("y")
        z_ptr = b.load_arg("z")
        n_val = b.load_arg("n")
        b.wait(x_ptr, y_ptr, z_ptr, n_val)

        # Compute byte capacity `n * 4` for buffer descriptor bounds checks.
        n_bytes = b.s("n_bytes")
        b.emit("s_lshl_b32", dsts=[n_bytes], srcs=[n_val, 2], comment="n * 4 bytes")

        rx = b.make_buffer_rsrc("rsrc_x", x_ptr, n_bytes)
        ry = b.make_buffer_rsrc("rsrc_y", y_ptr, n_bytes)
        rz = b.make_buffer_rsrc("rsrc_z", z_ptr, n_bytes)

        # Global byte offset: (wgid_x * wgsize + tid_x) * 4.
        wg_base = b.s("wg_base")
        wg_shift = wgsize.bit_length() - 1
        assert b.wgid_x is not None
        b.emit("s_lshl_b32", dsts=[wg_base], srcs=[b.wgid_x, wg_shift])
        gid = b.v("gid")
        b.emit("v_add_u32", dsts=[gid], srcs=[wg_base, b.tid_x])
        voff = b.v("voff")
        b.emit("v_lshlrev_b32", dsts=[voff], srcs=[2, gid], comment="byte offset")

        a = b.v("a")
        c = b.v("c")
        b.buffer_load(a, voff, rx, comment="load x[i]")
        b.buffer_load(c, voff, ry, comment="load y[i]")
        b.wait(a, c)

        out = b.v("out")
        b.emit("v_add_f32", dsts=[out], srcs=[a, c], comment="x[i] + y[i]")
        b.buffer_store(out, voff, rz, nt=True, comment="store z[i]")
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef("vadd_f32", args, body, wgsize=wgsize, target=target)
