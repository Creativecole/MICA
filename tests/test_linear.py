import os

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "kind,m,k", [("decode", 2, 2051), ("v1", 3, 9), ("v2", 19, 39), ("v3", 67, 145), ("v5_32", 19, 64), ("plain", 67, 145)]
)
def test_projection(kind, m, k):
    from inference_bench.linear import linear, select
    gen = torch.Generator().manual_seed(7)
    dtype = torch.float32 if kind in ("v1", "decode") else torch.bfloat16
    x, w = [torch.randint(-4, 5, (k, r), generator=gen).T.to(dtype) for r in (m, 17)]
    actual = linear(x, w, kind)
    torch.testing.assert_close(actual, x.float() @ w.float().T, atol=0, rtol=0)
    if kind not in ("plain", "v1", "v5_32"):
        assert select(x, w, "auto") == kind
        torch.testing.assert_close(torch.ops.mica.linear(x, w), actual, atol=0, rtol=0)


@pytest.mark.parametrize("scale", [None, 0.0, 0.01])
def test_flash_attention_scale_matches_sdpa(scale):
    from inference_bench.ops import flash_attention

    q = torch.ones((1, 1, 64), dtype=torch.bfloat16)
    k = torch.cat((q, -q), dim=1)
    v = torch.cat((q, torch.zeros_like(q)), dim=1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), scale=scale
    )
    actual = flash_attention(q, k, v, scale=scale)
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(torch.ops.mica.flash_attention(q, k, v, scale=scale), actual)
    if scale is None:
        torch.testing.assert_close(flash_attention(q, k, v), actual)
    elif scale == 0.0:
        compiled = torch.compile(flash_attention, fullgraph=True)
        torch.testing.assert_close(compiled(q, k, v, scale=scale), actual)


def test_linear_fp32_large_m_auto_fallback():
    from inference_bench.linear import linear, select
    x = torch.ones((20, 8), dtype=torch.float32)
    w = torch.ones((6, 8), dtype=torch.float32)
    assert select(x, w, "auto") == "v1"
    torch.testing.assert_close(linear(x, w, "auto"), x @ w.T, atol=0, rtol=0)


def test_linear_contract():
    from inference_bench.linear import linear
    x = torch.ones(2, 4)
    with pytest.raises(ValueError):
        linear(x, x.T)
    with pytest.raises(ValueError):
        linear(x, x, "v3")
    with pytest.raises(ValueError):
        linear(x.requires_grad_(), x)
    a = torch.empty((35, 9), device="meta", dtype=torch.bfloat16)
    assert linear(a, a).shape == (35, 35)


def test_dispatch_bf16_decode():
    from inference_bench.linear import linear
    x = torch.tensor([[1.5, -2.0]], dtype=torch.bfloat16)
    torch.testing.assert_close(linear(x, x), torch.tensor([[6.25]]), atol=0, rtol=0)


def test_custom_ops_opcheck_and_meta():
    from inference_bench.ops import flash_attention, rmsnorm, swiglu

    checks = ("test_schema", "test_faketensor", "test_aot_dispatch_static", "test_aot_dispatch_dynamic")
    gen = torch.Generator().manual_seed(11)

    x_lin = torch.randn((4, 16), generator=gen, dtype=torch.bfloat16)
    w_lin = torch.randn((8, 16), generator=gen, dtype=torch.bfloat16)
    torch.library.opcheck(torch.ops.mica.linear, (x_lin, w_lin, "auto"), test_utils=checks)

    q = torch.randn((1, 2, 16, 64), generator=gen, dtype=torch.bfloat16) * 0.4
    k = torch.randn((1, 1, 16, 64), generator=gen, dtype=torch.bfloat16) * 0.4
    v = torch.randn((1, 1, 16, 64), generator=gen, dtype=torch.bfloat16) * 0.4
    torch.library.opcheck(torch.ops.mica.flash_attention, (q, k, v, True, 0.0, True), test_utils=checks)

    x_rms = torch.randn((3, 64), generator=gen, dtype=torch.float32)
    w_rms = torch.randn((64,), generator=gen, dtype=torch.float32)
    torch.library.opcheck(torch.ops.mica.rmsnorm, (x_rms, w_rms, 1e-5), test_utils=checks)

    g_act = torch.randn((3, 64), generator=gen, dtype=torch.float32)
    u_act = torch.randn((3, 64), generator=gen, dtype=torch.float32)
    torch.library.opcheck(torch.ops.mica.swiglu, (g_act, u_act), test_utils=checks)

    # Meta tensor propagation across all custom ops.
    qm = torch.empty((2, 4, 33, 64), device="meta", dtype=torch.bfloat16)
    km = torch.empty((2, 2, 29, 64), device="meta", dtype=torch.bfloat16)
    assert flash_attention(qm, km, km, causal=True).shape == (2, 4, 33, 64)
    assert rmsnorm(torch.empty((5, 64), device="meta"), torch.empty((64,), device="meta")).shape == (5, 64)
    assert swiglu(torch.empty((5, 64), device="meta"), torch.empty((5, 64), device="meta")).shape == (5, 64)


def test_torch_compile_fullgraph_transformer_block():
    """Verify zero graph breaks (`fullgraph=True`) across composed MICA custom ops."""
    import torch.nn.functional as F
    from inference_bench.ops import flash_attention, linear, rmsnorm, swiglu

    gen = torch.Generator().manual_seed(23)
    d = 64
    w_norm1 = torch.randn((d,), generator=gen, dtype=torch.float32)
    w_norm2 = torch.randn((d,), generator=gen, dtype=torch.float32)
    wq = torch.randn((d, d), generator=gen, dtype=torch.bfloat16) * 0.2
    wk = torch.randn((d, d), generator=gen, dtype=torch.bfloat16) * 0.2
    wv = torch.randn((d, d), generator=gen, dtype=torch.bfloat16) * 0.2
    wo = torch.randn((d, d), generator=gen, dtype=torch.bfloat16) * 0.2
    wg = torch.randn((d, d), generator=gen, dtype=torch.bfloat16) * 0.2
    wu = torch.randn((d, d), generator=gen, dtype=torch.bfloat16) * 0.2

    def block(x: torch.Tensor) -> torch.Tensor:
        h = rmsnorm(x, w_norm1, 1e-5).to(torch.bfloat16)
        q = linear(h, wq, "auto").to(torch.bfloat16).unsqueeze(0)
        k = linear(h, wk, "auto").to(torch.bfloat16).unsqueeze(0)
        v = linear(h, wv, "auto").to(torch.bfloat16).unsqueeze(0)
        attn = flash_attention(q, k, v, causal=True).squeeze(0).to(torch.bfloat16)
        x1 = x + linear(attn, wo, "auto")
        h2 = rmsnorm(x1, w_norm2, 1e-5).to(torch.bfloat16)
        return x1 + swiglu(linear(h2, wg, "auto"), linear(h2, wu, "auto"))

    def ref_block(x: torch.Tensor) -> torch.Tensor:
        def ref_rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5) * w

        h = ref_rms(x, w_norm1).to(torch.bfloat16)
        q = (h.float() @ wq.float().T).to(torch.bfloat16).unsqueeze(0).unsqueeze(0)
        k = (h.float() @ wk.float().T).to(torch.bfloat16).unsqueeze(0).unsqueeze(0)
        v = (h.float() @ wv.float().T).to(torch.bfloat16).unsqueeze(0).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True).squeeze(0).squeeze(0).to(torch.bfloat16)
        x1 = x + (attn.float() @ wo.float().T)
        h2 = ref_rms(x1, w_norm2).to(torch.bfloat16)
        return x1 + F.silu(h2.float() @ wg.float().T) * (h2.float() @ wu.float().T)

    x16 = torch.randn((16, d), generator=gen, dtype=torch.float32) * 0.5
    explain = torch._dynamo.explain(block)(x16)
    assert explain.graph_count == 1
    assert explain.graph_break_count == 0

    eager_16 = block(x16)
    compiled_static = torch.compile(block, fullgraph=True)
    y_static = compiled_static(x16)
    torch.testing.assert_close(y_static, eager_16, atol=0, rtol=0)
    torch.testing.assert_close(y_static, ref_block(x16), atol=8e-2, rtol=5e-2)

    # Individual operator accuracy against PyTorch reference.
    h_ref = x16 * torch.rsqrt(x16.pow(2).mean(-1, keepdim=True) + 1e-5) * w_norm1
    torch.testing.assert_close(rmsnorm(x16, w_norm1, 1e-5), h_ref, atol=1e-5, rtol=1e-5)
    hb = h_ref.to(torch.bfloat16)
    qb = (hb.float() @ wq.float().T).to(torch.bfloat16).unsqueeze(0)
    kb = (hb.float() @ wk.float().T).to(torch.bfloat16).unsqueeze(0)
    vb = (hb.float() @ wv.float().T).to(torch.bfloat16).unsqueeze(0)
    attn_ref = F.scaled_dot_product_attention(
        qb.float().unsqueeze(0), kb.float().unsqueeze(0), vb.float().unsqueeze(0), is_causal=True
    ).squeeze(0)
    torch.testing.assert_close(flash_attention(qb, kb, vb, causal=True), attn_ref, atol=5e-3, rtol=5e-3)
    g_in, u_in = linear(hb, wg, "auto"), linear(hb, wu, "auto")
    torch.testing.assert_close(swiglu(g_in, u_in), F.silu(g_in) * u_in, atol=1e-5, rtol=1e-5)

    # Dynamic shapes across decode (M=8) and prefill (M=20) share one compiled graph without graph breaks.
    compiled_dyn = torch.compile(block, fullgraph=True, dynamic=True)
    for seq in (8, 20):
        xs = torch.randn((seq, d), generator=gen, dtype=torch.float32) * 0.5
        torch.testing.assert_close(compiled_dyn(xs), block(xs), atol=0, rtol=0)


def _check_inference_op(op, args):
    if args[0].dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        # PyTorch schema_check_mode calls allclose on FP8 inputs, unsupported
        # on CPU. Compare their storage exactly across the compiled call.
        before = [x.view(torch.uint8).clone() for x in args[:2]]
        torch.library.opcheck(op, args, test_utils=("test_faketensor", "test_aot_dispatch_dynamic"))
        compiled = torch.compile(op, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(*args), op(*args))
        for x, snapshot in zip(args[:2], before, strict=True):
            assert torch.equal(x.view(torch.uint8), snapshot)
    else:
        torch.library.opcheck(op, args)
    if target := os.environ.get("MICA_GPU"):
        assert torch.version.hip and torch.cuda.is_available()
        assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == target
        device_args = tuple(t.to("cuda:0") if isinstance(t, torch.Tensor) else t for t in args)
        torch.testing.assert_close(op(*device_args).cpu(), op(*args), atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_paged_attention_dispatch(dtype):
    from inference_bench.ops import paged_attention

    g = torch.Generator().manual_seed(7)
    q = torch.randn(2, 2, 128, generator=g).to(dtype)
    k, v = [torch.randn(4, 1, 16, 128, generator=g).to(dtype) for _ in range(2)]
    table = torch.tensor([[3, 0, 2], [-1, -1, -1]], dtype=torch.int32)
    lengths = torch.tensor([35, 0], dtype=torch.int32)
    args = q, k, v, table, lengths
    ks, vs = [t[table[0].long(), 0].reshape(-1, 128)[:35].float() for t in (k, v)]
    expected = torch.zeros_like(q, dtype=torch.float32)
    expected[0] = ((q[0].float() @ ks.T) / 128**0.5).softmax(-1) @ vs
    for split in ("auto", 1, 4):
        torch.testing.assert_close(paged_attention(*args, split_kv=split), expected, atol=2e-5, rtol=2e-5)
    if dtype == torch.bfloat16:
        _check_inference_op(torch.ops.mica.paged_attention, (*args, None, "4"))
        compiled = torch.compile(paged_attention, fullgraph=True, dynamic=True)
        torch.testing.assert_close(compiled(*args, split_kv=2), expected, atol=2e-5, rtol=2e-5)
        assert paged_attention(*(x.to("meta") for x in args)).shape == q.shape
        with pytest.raises(ValueError, match="active page"):
            paged_attention(q, k, v, table, lengths.flip(0))


def test_paged_attention_auto_long_sequence():
    from inference_bench.paged import _splits, paged_attention

    assert _splits(512, 16, 1) == 2 and _splits(512, 16, 256) == 1
    q = torch.ones(1, 1, 64)
    k = torch.ones(32, 1, 16, 64)
    v = torch.arange(512, dtype=torch.float32).view(32, 1, 16, 1).expand_as(k)
    out = paged_attention(q, k, v, torch.arange(32, dtype=torch.int32)[None],
                          torch.tensor([512], dtype=torch.int32), scale=0.0)
    torch.testing.assert_close(out, torch.full_like(q, 255.5))


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fnuz, torch.float8_e4m3fn])
def test_fp8_v5_linear(dtype):
    from inference_bench.linear import linear

    g = torch.Generator().manual_seed(27)
    a, b = [torch.randint(-5, 6, (rows, 67), generator=g).float().to(dtype) for rows in (17, 32)]
    expected = a.float() @ b.float().T
    torch.testing.assert_close(linear(a, b, "v5_fp8"), expected, rtol=0, atol=0)
    target = "gfx942" if dtype == torch.float8_e4m3fnuz else "gfx950"
    if os.environ.get("MICA_GPU", target) == target:
        _check_inference_op(linear, (a, b, "v5_fp8"))
    with pytest.raises(ValueError, match="E4M3"):
        linear(a.float(), b.float(), "v5_fp8")


def test_grouped_linear_and_moe():
    from inference_bench.ops import grouped_linear, moe

    g = torch.Generator().manual_seed(18)

    def tensor(*shape):
        return (torch.randn(shape, generator=g) * 0.25).bfloat16()

    x, gate_up, down = tensor(5, 17), tensor(4, 26, 17), tensor(4, 17, 13)
    logits = torch.tensor([[1., 1., 1., -3.], [0., 2., 0., 1.], [3., 1., 2., 0.],
                           [0., 3., 1., 2.], [1., 1., 1., 1.]])
    ids = logits.argsort(descending=True, stable=True)[:, :2]
    weights = logits.gather(1, ids).softmax(1)
    ref = torch.stack([w.float() @ a.float() for a, w in zip(x, gate_up[ids[:, 0]])])
    torch.testing.assert_close(grouped_linear(x, gate_up, ids[:, 0]), ref, atol=1e-5, rtol=1e-5)
    expected = torch.zeros_like(x, dtype=torch.float32)
    for t in range(len(x)):
        for i, e in enumerate(ids[t]):
            gate, up = (gate_up[e].float() @ x[t].float()).chunk(2)
            hidden = (torch.nn.functional.silu(gate) * up).bfloat16()
            expected[t] += weights[t, i] * (down[e].float() @ hidden.float())
    _check_inference_op(grouped_linear, (x, gate_up, ids[:, 0]))
    _check_inference_op(moe, (x, logits, gate_up, down))
    actual = moe(x, logits, gate_up, down)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    compiled = torch.compile(moe, fullgraph=True)
    torch.testing.assert_close(compiled(x, logits, gate_up, down), actual)
    with pytest.raises(ValueError, match="expert ID"):
        grouped_linear(x, gate_up, ids[:, 0] + 4)


def test_mxfp4_projection():
    from inference_bench.ops import mxfp4_linear

    x = torch.full((128, 3), 0x22, dtype=torch.uint8).T
    w = torch.full((5, 128), 0x22, dtype=torch.uint8)
    sx = torch.full((3, 8), 127, dtype=torch.uint8)
    sw = torch.full((5, 8), 126, dtype=torch.uint8)
    sx[1, 4:] = 128
    expected = torch.tensor([128., 192., 128.])[:, None].expand(-1, 5)
    torch.testing.assert_close(mxfp4_linear(x, w, sx, sw), expected)
    if os.environ.get("MICA_GPU", "gfx950") == "gfx950":
        _check_inference_op(mxfp4_linear, (x, w, sx, sw))
    compiled = torch.compile(mxfp4_linear, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, w, sx, sw), expected)
    with pytest.raises(ValueError, match="scale"):
        mxfp4_linear(x, w, sx[:, :-1], sw)
    with pytest.raises(ValueError, match="128"):
        mxfp4_linear(x[:, :-1], w[:, :-1], sx, sw)


@pytest.mark.parametrize("m", [1, 16])
def test_bf16_decode_keeps_weight_storage_and_handles_strided_inputs(m):
    from inference_bench.linear import linear, prepare, select

    x = torch.randn(m, 259, dtype=torch.bfloat16)
    w = torch.randn(5, 259, dtype=torch.bfloat16)
    for kind in ("auto", "decode"):
        selected = select(x, w, kind)
        assert selected == "decode_bf16"
        grid, (a, b, out), args = prepare(x, w, selected)
        assert grid == (5, m, 1) and args == (5, 518)
        assert a.data_ptr() == x.data_ptr() and b.data_ptr() == w.data_ptr()
        assert out.dtype == torch.float32
        for step in (1, 2):
            xx, ww = x[:, ::step], w[:, ::step]
            torch.testing.assert_close(linear(xx, ww, kind), linear(xx.float(), ww.float(), "decode"),
                                       rtol=0, atol=0)


def test_decode_bf16_overlapping_rows_and_logical_negation():
    from inference_bench.linear import linear

    w = torch.randn(5, 17, dtype=torch.bfloat16)
    for x in (w[1:3], w, torch._neg_view(w[:1])):
        expected = linear(x.float(), w.float(), "decode")
        torch.testing.assert_close(linear(x, w), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="decode_bf16 requires BF16"):
        linear(w.float(), w.float(), "decode_bf16")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_auto_table_exact_shape_split_and_budget(target):
    from inference_bench.linear import linear, select, use_gemm_dispatch
    from mica.autotune import build_gemm_dispatch_table

    shapes = [(32, 128, 64), (32, 128, 1024)]
    table = build_gemm_dispatch_table(shapes, target=target)
    with use_gemm_dispatch(table):
        for m, n, k in shapes:
            a, w = [torch.randint(-2, 3, (k, r)).T.bfloat16() for r in (m, n)]
            choice = select(a, w, "auto")
            assert choice.cfg.target == target
            assert (choice.cfg.split_k > 1) == (k == 1024)
            torch.testing.assert_close(linear(a, w), a.float() @ w.float().T, rtol=0, atol=0)
            assert select(a, w, "v2") == "v2"
            assert select(a[:17], w, "auto") == "v2"
            assert select(a.float(), w.float(), "auto") == "v1"
        table["shapes"]["32x128x1024"]["workspace_bytes"] = 0
        with use_gemm_dispatch(table, max_workspace_bytes=0):
            assert select(a, w, "auto") == "v2"
        assert select(a, w, "auto") == choice
    assert select(a, w, "auto") == "v2"
    with pytest.raises(ValueError, match="preset"):
        with use_gemm_dispatch(dict(table, target="gfx942" if target == "gfx950" else "gfx950")):
            pass


def test_packed_bf16_decode_opt_in():
    from inference_bench.linear import linear, select

    a, w = [torch.randn(r, 2050).bfloat16() for r in (2, 3)]
    assert select(a, w, "auto") == "decode_bf16"
    torch.testing.assert_close(linear(a, w, "decode_bf16x2"), a.float() @ w.float().T,
                               atol=1e-4, rtol=1e-5)
    with pytest.raises(ValueError, match="even K"):
        linear(a[:, 1:], w[:, 1:], "decode_bf16x2")


def test_tune_linear_rejects_slower_candidates(monkeypatch):
    from inference_bench import tune_linear as tuning
    from inference_bench.linear import linear, select, use_gemm_dispatch
    from mica.autotune import build_gemm_dispatch_table

    table = build_gemm_dispatch_table([(32, 128, 64)])
    w = torch.ones(128, 64, dtype=torch.bfloat16)
    a, b = w[:1], w[:32]

    def elapsed(x, w):
        if select(x, w, "auto") in ("decode_bf16", "v2"):
            return 10
        return 5 if x.shape[0] == 1 else 12

    monkeypatch.setattr(tuning, "_sample", elapsed)
    tuned = tuning.tune_linear(table, [(a, w), (b, w)], repeats=3)
    assert tuned["measured_on"] == "cpu"
    assert list(tuned["shapes"]) == ["1x128x64"]
    compiled = torch.compile(linear, backend="eager", fullgraph=True)
    with use_gemm_dispatch(tuned):
        torch.testing.assert_close(compiled(a, w), a.float() @ w.float().T)
        assert select(a, w, "auto") == "decode_bf16x2"
        assert select(b, w, "auto") == "v2"
    with use_gemm_dispatch(dict(tuned, measured_on="cuda")):
        assert select(a, w, "auto") == "decode_bf16"
