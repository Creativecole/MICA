"""E8M0 scale words for the CDNA4 16x16x128 scaled MFMA."""

from mica.ops import O


class BlockScales:
    """One E8M0 byte per 32 K elements, ordered by logical input row."""

    def __init__(self, b, cfg, sa, sb, m, n, stride, wg_y, wg_x, wm, wn, j, g, k_base, k_tiles):
        self.b = b
        pitch = b.S.u32()
        b.emit(O.s_lshr_b32(pitch, stride, 4))
        self.offset = b.S.u32()
        b.emit(O.s_lshr_b32(self.offset, k_base, 4))
        # Both drain arms consume the final tile, including a one-tile launch.
        self.last = self.offset + (k_tiles - 1) * 4 if cfg.double_buffer else None
        self.shift = g << 3

        def rows(tag, ptr, count, wg, wave, tile, sub):
            desc = b.make_buffer_rsrc(tag, ptr, count * pitch)
            start = wg * tile + wave * (sub * 16)
            return desc, [(j + (start + i * 16)) * pitch for i in range(sub)]

        self.a = rows("scale_a_desc", sa, m, wg_y, wm, cfg.tile_m, cfg.m_sub)
        self.b_rows = rows("scale_b_desc", sb, n, wg_x, wn, cfg.tile_n, cfg.n_sub)

    def load(self, drain):
        b = self.b
        offset = self.last if drain else self.offset

        def issue(desc, rows):
            words = [b.V.u32() for _ in rows]
            for word, row in zip(words, rows, strict=True):
                b.emit(O.buffer_load(word, row, desc, soffset=offset))
            return words

        xs, ys = issue(*self.a), issue(*self.b_rows)
        # Advance on compute, independent of the ping-pong prefetch cursor.
        if not drain:
            b.emit(O.s_add_u32(self.offset, self.offset, 4))
        b.wait(*xs, *ys)
        for word in (*xs, *ys):
            b.emit(O.v_lshrrev_b32(word, self.shift, word))
            b.emit(O.v_and_b32(word, 255, word))
        return xs, ys
