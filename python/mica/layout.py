"""Static tensor Layout and XOR Swizzle algebra with CDNA LDS bank-conflict proofs.

Provides CuTe-inspired coordinate-to-offset composition without opaque code generation:
every offset expression is evaluated statically in Python before emitting explicit CDNA
instructions, and `analyze_lds_banks` proves whether a 64-lane wavefront access pattern
is bank-conflict-free across CDNA 3 (32 banks) or CDNA 4 (64 banks).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import Any, Iterable, Sequence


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
        if any(d < 0 for d in self.stride):
            raise ValueError("cosize requires non-negative strides")
        return 1 + sum((s - 1) * d for s, d in zip(self.shape, self.stride))

    def is_injective(self) -> bool:
        """Returns True iff distinct valid coordinates map to distinct linear element offsets.

        Distinguishes injective writable tensor layouts from broadcast or overlapping views
        (such as zero-stride axes with extent > 1 or interleaved colliding strides).
        """
        if any(extent > 1 and step == 0 for step, extent in zip(self.stride, self.shape)):
            return False
        if all(step >= 0 for step in self.stride):
            span = 1
            for step, extent in sorted(zip(self.stride, self.shape)):
                if extent > 1 and step < span:
                    offsets = {self(*c) for c in product(*map(range, self.shape))}
                    return len(offsets) == self.size()
                span += (extent - 1) * step
            return True
        offsets = {self(*c) for c in product(*map(range, self.shape))}
        return len(offsets) == self.size()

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
        if pad_elems < 0:
            raise ValueError("pad_elems must be non-negative")
        rows, cols = self.shape
        return Layout((rows, cols), (cols + pad_elems, 1))

    def tile(self, tile_m: int, tile_n: int) -> tuple[Layout, Layout]:
        """Splits a 2D layout into (outer_tile_grid, inner_tile_layout)."""
        if len(self.shape) != 2:
            raise ValueError("tile() applies to 2D layouts")
        if tile_m <= 0 or tile_n <= 0:
            raise ValueError("tile dimensions must be positive")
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
        if offset < 0:
            raise ValueError("swizzle offset must be non-negative")
        if self.bits == 0:
            return offset
        mask = (1 << self.bits) - 1
        return offset ^ (((offset >> self.shift) & mask) << self.base)

    def is_involution(self) -> bool:
        """Returns True iff `S(S(x)) == x` for all addresses (disjoint bit windows or `bits == 0`)."""
        return self.bits == 0 or abs(self.base - self.shift) >= self.bits

    def inverse(self, offset: int) -> int:
        """Exact two-sided inverse for every valid swizzle, including overlapping bit windows.

        Because `T(x) = ((x >> shift) & ((1 << bits) - 1)) << base` is GF(2)-linear and
        nilpotent with `T^(bits + 1) = 0` whenever `base != shift`, iterating
        `(I ^ T)^(-1)(y) = y ^ T(y) ^ T^2(y) ^ ... ^ T^bits(y)` recovers the unique
        preimage in at most `bits` steps.
        """
        if offset < 0:
            raise ValueError("swizzle offset must be non-negative")
        if self.bits == 0:
            return offset
        mask = (1 << self.bits) - 1
        acc = offset
        term = offset
        for _ in range(self.bits):
            term = ((term >> self.shift) & mask) << self.base
            if term == 0:
                break
            acc ^= term
        return acc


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
        if not self.layout.is_injective():
            raise ValueError("layout aliases elements")

    def byte_offset(self, *coords: int, check_bounds: bool = False) -> int:
        """Returns the swizzled byte offset for logical coordinates."""
        if check_bounds:
            if len(coords) != len(self.layout.shape):
                raise ValueError(f"expected {len(self.layout.shape)} coords, got {len(coords)}")
            if any(c < 0 or c >= s for c, s in zip(coords, self.layout.shape)):
                raise ValueError(f"coords {coords} out of bounds for shape {self.layout.shape}")
        raw = self.layout(*coords) * self.elem_bytes
        return self.swizzle(raw)

    def bytes_required(self) -> int:
        """Total backing bytes required for this LDS tile."""
        if not self.swizzle.bits:
            return self.layout.cosize() * self.elem_bytes
        return max(self.byte_offset(*c) for c in product(*map(range, self.layout.shape))) + self.elem_bytes

    def to_certificate_spec(
        self,
        sample_coords: Sequence[Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        """Serializes this layout and swizzle to the JSON input spec for `mica-layout-check`."""
        if sample_coords is None:
            pts: list[list[int]] = []
            for pt in (
                [0 for _ in self.layout.shape],
                [s // 2 for s in self.layout.shape],
                [s - 1 for s in self.layout.shape],
            ):
                if pt not in pts:
                    pts.append(pt)
        else:
            pts = [list(c) for c in sample_coords]
            for pt in pts:
                if len(pt) != len(self.layout.shape):
                    raise ValueError(f"expected {len(self.layout.shape)} coords, got {len(pt)}")
                if any(c < 0 or c >= s for c, s in zip(pt, self.layout.shape)):
                    raise ValueError(f"sample coord {pt} out of bounds for shape {self.layout.shape}")
        return {
            "mode": "swizzled_layout",
            "shape": list(self.layout.shape),
            "stride": list(self.layout.stride),
            "bits": self.swizzle.bits,
            "base": self.swizzle.base,
            "shift": self.swizzle.shift,
            "elem_bytes": self.elem_bytes,
            "expected_bytes_required": self.bytes_required(),
            "sample_coords": [
                {
                    "coords": pt,
                    "expected_byte_offset": self.byte_offset(*pt),
                }
                for pt in pts
            ],
        }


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
    if banks <= 0:
        raise ValueError("banks must be positive")
    if phase_lanes <= 0:
        raise ValueError("phase_lanes must be positive")
    if not offs:
        raise ValueError("byte_offsets must be non-empty")
    if access_bytes % 4 != 0 or access_bytes <= 0:
        raise ValueError("access_bytes must be a positive multiple of 4")
    for byte_addr in offs:
        if byte_addr < 0:
            raise ValueError("byte_offsets must be non-negative")
        if byte_addr % 4 != 0:
            raise ValueError("byte_offsets must be 4-byte aligned")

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
