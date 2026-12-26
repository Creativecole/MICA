"""Native tiled low-precision GEMM and grouped schedules."""

import numpy as np
import pytest

from kernels import GemmV5Config, build_gemm_v5_tiled, gemm_v5_grid
from mica import compile
from mica.verify_regalloc import validate_compiled_regalloc
from tests.test_llm_kernels import (
    _compile_verify_opt, _decode_e4m3_fnuz, _decode_e4m3_ocp, _run_both,
)


def _execute(kd, grid, args):
    assert validate_compiled_regalloc(compile(kd))["status"] == "CHECKED"
    orig, opt = _compile_verify_opt(kd, kd.target)
    arrays, _ = _run_both(orig, opt, kd.name, grid, lambda: tuple(
        x.copy() if isinstance(x, np.ndarray) else x for x in args
    ))
    return arrays


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("tk,db,sk", [(64, True, 1), (128, False, 1), (128, True, 2)])
def test_tiled_fp8(target, tk, db, sk):
    cfg = GemmV5Config(tile_m=64, tile_n=64, tile_k=tk, input_dtype="fp8", target=target,
                       double_buffer=db, split_k=sk)
    m, n, k = 64, 128, tk * 3 * sk
    rng = np.random.default_rng(34)
    a, b = [rng.integers(0, 65, (r, k), dtype=np.uint8) for r in (m, n)]
    decode = _decode_e4m3_fnuz if target == "gfx942" else _decode_e4m3_ocp
    lut = np.array([decode(v) for v in range(256)], np.float32)
    args = (a, b, np.zeros((sk, m, n), np.float32), m, n, 3, k)
    result = _execute(build_gemm_v5_tiled(cfg), gemm_v5_grid(m, n, k, cfg), args)[2]
    for part in range(sk):
        sl = slice(part * k // sk, (part + 1) * k // sk)
        np.testing.assert_allclose(result[part], lut[a[:, sl]] @ lut[b[:, sl]].T, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("steps,db,sk", [(1, True, 1), (2, True, 1), (3, False, 1), (3, True, 2)])
def test_tiled_mxfp4(steps, db, sk):
    from tests.test_llm_kernels import _decode_e2m1

    cfg = GemmV5Config(tile_m=64, tile_n=64, tile_k=128, input_dtype="mxfp4",
                       target="gfx950", double_buffer=db, split_k=sk)
    m, n, k = 64, 128, steps * 128 * sk
    rng = np.random.default_rng(45)
    a, b = [rng.integers(0, 256, (r, k // 2), dtype=np.uint8) for r in (m, n)]
    sa, sb = [rng.integers(125, 130, (r, k // 32), dtype=np.uint8) for r in (m, n)]
    lut = np.array([_decode_e2m1(i) for i in range(16)], np.float32)

    def unpack(x, scale):
        pair = np.stack([x & 15, x >> 4], axis=-1)
        return lut[pair].reshape(-1, k) * np.repeat(np.exp2(scale.astype(np.float32) - 127), 32, axis=1)

    args = (a, b, sa, sb, np.zeros((sk, m, n), np.float32), m, n, steps, k // 2)
    result = _execute(build_gemm_v5_tiled(cfg), gemm_v5_grid(m, n, k, cfg), args)[4]
    af, bf = unpack(a, sa), unpack(b, sb)
    for part in range(sk):
        sl = slice(part * k // sk, (part + 1) * k // sk)
        np.testing.assert_allclose(result[part], af[:, sl] @ bf[:, sl].T, atol=1e-5, rtol=1e-5)


def test_unsupported_input_layouts():
    with pytest.raises(ValueError, match="gfx950"):
        GemmV5Config(input_dtype="mxfp4", tile_k=128, target="gfx942")
    with pytest.raises(ValueError, match="tile_k"):
        GemmV5Config(input_dtype="mxfp4", tile_k=64, target="gfx950")
    with pytest.raises(ValueError, match="tile_k"):
        GemmV5Config(input_dtype="fp8", tile_k=32)
