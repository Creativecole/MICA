"""Static tensor Layout and XOR Swizzle algebra with CDNA LDS bank-conflict proofs.

Provides CuTe-inspired coordinate-to-offset composition without opaque code generation:
every offset expression is evaluated statically in Python before emitting explicit CDNA
instructions, and `analyze_lds_banks` proves whether a 64-lane wavefront access pattern
is bank-conflict-free across CDNA 3 (32 banks) or CDNA 4 (64 banks).
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Layout:
    """Affine multi-dimensional coordinate-to-element-index mapping: sum(c_i * stride_i)."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.shape) != len(self.stride):
            raise ValueError(f"shape {self.shape} and stride {self.stride} rank mismatch")
        if any(s <= 0 for s in self.shape):
            raise ValueError(f"all shape extents must be positive, got {self.shape}")

    @classmethod
    def row_major(cls, *shape: int) -> Layout:
        """Creates a compact C-contiguous (row-major) layout."""
        strides: list[int] = []
        acc = 1
        for dim in reversed(shape):
            strides.append(acc)
            acc *= dim
        return cls(tuple(shape), tuple(reversed(strides)))

    @classmethod
    def col_major(cls, *shape: int) -> Layout:
        """Creates a compact Fortran-contiguous (column-major) layout."""
        strides: list[int] = []
        acc = 1
        for dim in shape:
            strides.append(acc)
            acc *= dim
        return cls(tuple(shape), tuple(strides))

    def size(self) -> int:
        """Total number of logical elements."""
        total = 1
        for s in self.shape:
            total *= s
        return total

    def cosize(self) -> int:
        """Minimum linear span required in backing memory."""
        return 1 + sum((s - 1) * d for s, d in zip(self.shape, self.stride))

    def __call__(self, *coords: int) -> int:
        """Evaluates the linear element offset for logical coordinates."""
        if len(coords) != len(self.shape):
            raise ValueError(f"expected {len(self.shape)} coords, got {len(coords)}")
        return sum(c * d for c, d in zip(coords, self.stride))

    def byte_offset(self, *coords: int, elem_bytes: int = 2) -> int:
        """Evaluates the byte offset for logical coordinates."""
        return self(*coords) * elem_bytes

    def padded(self, pad_elems: int) -> Layout:
        """Returns a 2D row-major layout with `pad_elems` padding appended to each row."""
        if len(self.shape) != 2:
            raise ValueError("padded() applies to 2D layouts")
        rows, cols = self.shape
        return Layout((rows, cols), (cols + pad_elems, 1))

    def tile(self, tile_m: int, tile_n: int) -> tuple[Layout, Layout]:
        """Splits a 2D layout into (outer_tile_grid, inner_tile_layout)."""
        if len(self.shape) != 2:
            raise ValueError("tile() applies to 2D layouts")
        m, n = self.shape
        if m % tile_m != 0 or n % tile_n != 0:
            raise ValueError(f"shape {(m, n)} is not divisible by tile {(tile_m, tile_n)}")
        sm, sn = self.stride
        outer = Layout((m // tile_m, n // tile_n), (sm * tile_m, sn * tile_n))
        inner = Layout((tile_m, tile_n), (sm, sn))
        return outer, inner


@dataclass(frozen=True)
class Swizzle:
    """Bitwise XOR swizzle permutation: `addr ^ (((addr >> shift) & ((1 << bits) - 1)) << base)`.

    Operates on byte addresses (or element indices before scaling) to eliminate LDS bank
    conflicts when transposing or striding across matrix tiles.
    """

    bits: int
    base: int
    shift: int

    def __post_init__(self) -> None:
        if self.bits < 0 or self.base < 0 or self.shift < 0:
            raise ValueError("Swizzle parameters must be non-negative")

        if self.bits and self.base == self.shift:
            raise ValueError("XOR would erase address bits")

    def __call__(self, offset: int) -> int:
        if self.bits == 0:
            return offset
        mask = (1 << self.bits) - 1
        return offset ^ (((offset >> self.shift) & mask) << self.base)


@dataclass(frozen=True)
class SwizzledLayout:
    """Composition of an affine [`Layout`] and a byte-space [`Swizzle`]."""

    layout: Layout
    swizzle: Swizzle
    elem_bytes: int = 2

    def __post_init__(self) -> None:
        width = self.elem_bytes
        if width <= 0 or width & (width - 1):
            raise ValueError("element width must be a power of two")
        if self.swizzle.bits and self.swizzle.base < width.bit_length() - 1:
            raise ValueError("swizzle may misalign elements")
        if any(step < 0 for step in self.layout.stride):
            raise ValueError("negative strides require a shifted origin")
        # XOR with a nonzero bit displacement is invertible. Check the
        # underlying affine layout separately for aliased coordinates.
        span = 1
        for step, extent in sorted(zip(self.layout.stride, self.layout.shape)):
            if extent > 1 and step < span:
                offsets = {self.layout(*c) for c in product(*map(range, self.layout.shape))}
                if len(offsets) != self.layout.size():
                    raise ValueError("layout aliases elements")
                break
            span += (extent - 1) * step

    def byte_offset(self, *coords: int) -> int:
        """Returns the swizzled byte offset for logical coordinates."""
        raw = self.layout(*coords) * self.elem_bytes
        return self.swizzle(raw)

    def bytes_required(self) -> int:
        """Total backing bytes required for this LDS tile."""
        if not self.swizzle.bits:
            return self.layout.cosize() * self.elem_bytes
        return max(self.byte_offset(*c) for c in product(*map(range, self.layout.shape))) + self.elem_bytes


@dataclass(frozen=True)
class BankConflictReport:
    """Static proof of LDS bank utilization and worst-case N-way bank conflict factor."""

    banks: int
    phase_lanes: int
    access_bytes: int
    max_way_conflict: int
    conflict_free: bool
    phase_details: tuple[int, ...]

    def summary(self) -> str:
        """Concise one-line report."""
        status = "CONFLICT-FREE" if self.conflict_free else f"{self.max_way_conflict}-WAY CONFLICT"
        return (
            f"LDS({self.banks} banks, {self.access_bytes}B/lane, {self.phase_lanes} lanes/phase): "
            f"{status} (per-phase max ways={list(self.phase_details)})"
        )


def analyze_lds_banks(
    byte_offsets: Sequence[int] | Iterable[int],
    *,
    banks: int = 32,
    access_bytes: int = 4,
    phase_lanes: int = 32,
) -> BankConflictReport:
    """Statically checks LDS bank conflicts for a 64-lane CDNA wavefront access pattern.

    On CDNA 3 (`gfx942`), 32 banks of 4 bytes each serve 32 lanes per phase (two phases for
    wave64, with 16 lanes/phase for `ds_read_b64` and 8 lanes/phase for `ds_read_b128`).
    Multiple lanes hitting the exact same 32-bit dword address broadcast without conflict;
    lanes hitting *distinct* dwords in the same bank cause an N-way bank conflict.
    """
    offs = list(byte_offsets)
    if not offs:
        raise ValueError("byte_offsets must be non-empty")
    if access_bytes % 4 != 0 or access_bytes <= 0:
        raise ValueError("access_bytes must be a positive multiple of 4")

    dwords_per_lane = access_bytes // 4
    effective_phase = max(1, phase_lanes // dwords_per_lane)
    phase_maxes: list[int] = []

    for start in range(0, len(offs), effective_phase):
        chunk = offs[start : start + effective_phase]
        # Map bank -> set of distinct dword addresses accessed in this cycle (broadcasts deduplicate).
        bank_addrs: dict[int, set[int]] = {}
        for byte_addr in chunk:
            base_dw = byte_addr // 4
            for k in range(dwords_per_lane):
                dw = base_dw + k
                bank = dw % banks
                bank_addrs.setdefault(bank, set()).add(dw)
        max_ways = max((len(addrs) for addrs in bank_addrs.values()), default=1)
        phase_maxes.append(max_ways)

    worst = max(phase_maxes, default=1)
    return BankConflictReport(
        banks=banks,
        phase_lanes=effective_phase,
        access_bytes=access_bytes,
        max_way_conflict=worst,
        conflict_free=(worst == 1),
        phase_details=tuple(phase_maxes),
    )


def lds_bank_histogram(byte_offsets: Sequence[int], banks: int = 32) -> dict[int, int]:
    """Counts distinct dword accesses per LDS bank for diagnostic plotting."""
    counts = Counter((off // 4) % banks for off in byte_offsets)
    return dict(sorted(counts.items()))
