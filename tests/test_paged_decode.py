"""Paged decode on native code objects before and after scheduling."""

import numpy as np
import pytest

from kernels import build_paged_attention, build_paged_attention_merge, paged_attention_grid
from mica import compile, simulate_perf_timeline
from mica.verify_regalloc import validate_compiled_regalloc
from tests.test_llm_kernels import _compile_verify_opt, _run_both


def _run(kdef, grid, args):
    ck = compile(kdef)
    assert validate_compiled_regalloc(ck)["status"] == "CHECKED"
    orig, opt = _compile_verify_opt(kdef, kdef.target)
    for image in (orig, opt):
        report = simulate_perf_timeline(image, loop_iters=2, max_events=128)
        assert report["summary"]["total_cycles"] > 0
    return _run_both(orig, opt, kdef.name, grid, lambda: tuple(
        x.copy() if isinstance(x, np.ndarray) else x for x in args
    ))[0]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("d,kind,split,gqa", [
    (64, "fp32", 1, 1), (128, "fp32", 2, 2), (64, "fp16", 4, 4),
    (128, "bf16", 8, 2), (128, "fp16", 16, 1), (64, "bf16", 1, 2),
])
def test_paged_decode(target, d, kind, split, gqa):
    rng = np.random.default_rng(120)
    seqs, heads, block = 4, 4, 4
    kvheads = heads // gqa

    def inputs(shape):
        x = rng.normal(0, 1, shape).astype(np.float32)
        if kind == "bf16":
            data = (x.view(np.uint32) >> 16).astype(np.uint16)
            return data, (data.astype(np.uint32) << 16).view(np.float32)
        data = x.astype(np.float16) if kind == "fp16" else x
        return data, data.astype(np.float32)

    q, qf = inputs((seqs, heads, d))
    k, kf = inputs((7, kvheads, block, d))
    v, vf = inputs(k.shape)
    table = np.array([[-1]*5, [4, -1, -1, -1, -1], [2, 0, -1, -1, -1], [6, 2, 3, 0, 6]], np.int32)
    lengths = np.array([0, 1, 8, 19], np.int32)
    scale = np.float32(0.9)
    cfg = dict(head_dim=d, block_size=block, gqa_ratio=gqa, split_kv=split)
    grid = paged_attention_grid(seqs, heads, num_kv_heads=kvheads, num_blocks=7, max_blocks=5, **cfg)
    kd = build_paged_attention(target=target, dtype=kind, page_loop=True, **cfg)
    shape = (*q.shape[:2], split, d + 2) if split > 1 else q.shape
    args = (q, k, v, table, lengths, np.full(shape, np.nan, np.float32), heads, kvheads, 5, scale)
    out = _run(kd, grid, args)[5]
    assert np.isfinite(out).all()
    if split > 1:
        assert np.all(out[0, :, :, -1] == 0)
        merge = build_paged_attention_merge(target=target, head_dim=d, split_kv=split)
        out = _run(merge, (heads, seqs, 1), (out, np.full_like(qf, np.nan), heads))[1]
    expected = np.zeros_like(qf)
    for s, length in enumerate(lengths):
        if not length:
            continue
        pos = np.arange(length)
        for h in range(heads):
            idx = (table[s, pos // block], h // gqa, pos % block)
            score = (kf[idx].astype(np.float64) @ qf[s, h]) * scale
            w = np.exp(score - max(score))
            expected[s, h] = (w / w.sum()) @ vf[idx]
    np.testing.assert_allclose(out, expected, atol=2e-5, rtol=2e-5)
    ref = build_paged_attention(target=target, dtype=kind, use_dpp=False, head_dim=d,
                                block_size=block, gqa_ratio=gqa, page_loop=False)
    baseline = np.zeros_like(qf)
    compile(ref).emulate(grid=(heads, seqs, 1), args=(*args[:5], baseline, *args[6:]), check_async=True)
    np.testing.assert_allclose(out, baseline, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("split", [0, -1, 3, 32, True])
def test_paged_split_contract(split):
    with pytest.raises(ValueError, match="split_kv"):
        build_paged_attention(split_kv=split)
