"""CPU execution of native MICA code objects using Python buffer arguments."""

from __future__ import annotations

import ctypes
import json
import operator
import struct
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from mica import _native


@dataclass(frozen=True)
class TraceConfig:
    """Trace one wave, recording register changes for one lane up to limit events."""

    group: tuple[int, int] = (0, 0)
    wave: int = 0
    lane: int = 0
    limit: int = 4096
    group_z: int = 0


def _bounded_int(value: int, upper: int, name: str) -> int:
    if not isinstance(value, bool):
        try:
            n = operator.index(value)
        except TypeError:
            pass
        else:
            if 0 <= n <= upper:
                return n
    raise ValueError(f"expected {name} as an integer in 0..{upper}")


@dataclass(frozen=True)
class _Launch:
    """One immutable input snapshot, shared by all executions of a differential check."""

    grid: tuple[int, int, int]
    packed: tuple[tuple[bool, int], ...]
    buffers: tuple[bytes, ...]

    def run(
        self, image: bytes, *, symbol: str, trace: TraceConfig | bool = False,
        check_async: bool = False, async_schedules: int = 0, async_seed: int = 0,
    ) -> tuple[dict[str, Any], list[bytes]]:
        if trace is True:
            trace = TraceConfig()
        config = None if trace is False else json.dumps(asdict(trace))
        report, updated = _native.emulate_co(
            image, symbol, self.grid, self.packed, self.buffers, config, check_async,
            _bounded_int(async_schedules, 64, "async_schedules"),
            _bounded_int(async_seed, 2**64 - 1, "async_seed"),
        )
        if len(updated) != len(self.buffers) or any(
            len(a) != len(b) for a, b in zip(self.buffers, updated, strict=True)
        ):
            raise ValueError("emulator returned an unexpected buffer layout")
        return json.loads(report), updated


def _prepare_launch(
    grid: tuple[int, int, int], args: Sequence[Any],
) -> tuple[_Launch, list[memoryview]]:
    groups, y, z = map(operator.index, grid)
    if not 0 < groups < 2**32 or not 0 < y <= 65535 or not 0 < z <= 65535:
        raise ValueError("expected grid (positive u32, 1..65535, 1..65535)")
    spans: list[tuple[int, int]] = []
    buffers: list[memoryview] = []
    packed: list[tuple[bool, int]] = []
    for arg in args:
        if isinstance(arg, bool):
            raise ValueError("expected numeric buffer or integer/f32 scalar, got bool")
        if isinstance(arg, float):
            packed.append((False, struct.unpack("<I", struct.pack("<f", arg))[0]))
            continue
        try:
            value = operator.index(arg)
        except TypeError:
            try:
                view = memoryview(arg)
            except TypeError as exc:
                raise ValueError("expected nonempty writable C-contiguous numeric buffer") from exc
            if view.readonly and view.ndim == 0 and view.format in {"e", "f", "d"}:
                packed.append((False, struct.unpack("<I", struct.pack("<f", float(arg)))[0]))
                continue
            if (
                view.readonly or not view.c_contiguous or not view.nbytes
                or view.format not in {"b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "e", "f", "d"}
            ):
                raise ValueError("expected nonempty writable C-contiguous numeric buffer")
            view = view.cast("B")
            start = ctypes.addressof(ctypes.c_ubyte.from_buffer(view))
            span = (start, start + view.nbytes)
            if span not in spans:
                if any(start < hi and lo < span[1] for lo, hi in spans):
                    raise ValueError("partially overlapping arguments")
                spans.append(span)
                buffers.append(view)
            packed.append((True, spans.index(span)))
        else:
            if not -(2**63) <= value < 2**64:
                raise ValueError("expected raw 64-bit integer scalar")
            packed.append((False, value & 0xFFFF_FFFF_FFFF_FFFF))

    launch = _Launch((groups, y, z), tuple(packed), tuple(bytes(b) for b in buffers))
    return launch, buffers


def emulate_co(
    image: bytes, *, symbol: str, grid: tuple[int, int, int], args: Sequence[Any],
    trace: TraceConfig | bool = False, check_async: bool = False,
    async_schedules: int = 0, async_seed: int = 0,
) -> dict[str, Any]:
    """Execute an X, XY or XYZ grid with writable contiguous buffers and raw u32 scalars.

    Buffer writes are committed only after successful execution. Identical views
    share device storage. Partially overlapping views are unsupported.
    check_async replays in reverse workgroup and wave order with delayed stores.
    async_schedules adds seeded randomized wave-interleaving schedules (0..64).
    """
    launch, buffers = _prepare_launch(grid, args)
    report, updated = launch.run(
        image, symbol=symbol, trace=trace, check_async=check_async,
        async_schedules=async_schedules, async_seed=async_seed,
    )
    for view, data in zip(buffers, updated, strict=True):
        view[:] = data
    return report


def bf16_bits(values: Any) -> Any:
    """Pack FP32 inputs into contiguous NumPy uint16 storage, rounding ties to even."""
    import numpy as np

    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    upper = bits >> 16
    rounded = (bits + 0x7FFF + (upper & 1)) >> 16
    # A NaN whose payload is entirely in the discarded bits must remain a NaN.
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return np.ascontiguousarray(np.where(nan, upper | 0x40, rounded), dtype=np.uint16)


def fp8_bits(values: Any, target: str) -> Any:
    """Pack E4M3 with finite saturation and ties to even. Preserve NaNs."""
    import numpy as np

    if target not in ("gfx942", "gfx950"):
        raise ValueError("expected gfx942 or gfx950")
    fnuz = target == "gfx942"
    bias = 8 if fnuz else 7
    codes = np.arange(128 if fnuz else 127, dtype=np.int32)
    exp, frac = np.divmod(codes, 8)
    levels = np.ldexp(np.where(exp == 0, 0, 1) + frac / 8, np.maximum(exp, 1) - bias)
    midpoints = (levels[:-1] + levels[1:]) / 2
    x = np.asarray(values, dtype=np.float32)
    magnitude = np.abs(x)
    lo = np.searchsorted(midpoints, magnitude)
    tie = magnitude == midpoints[np.minimum(lo, len(midpoints) - 1)]
    rounded = lo + (tie & (lo % 2 == 1))
    negative = np.signbit(x) & (rounded != 0) if fnuz else np.signbit(x)
    bits = rounded | (negative.astype(np.int32) << 7)
    return np.ascontiguousarray(np.where(np.isnan(x), 128 if fnuz else 127, bits), dtype=np.uint8)
