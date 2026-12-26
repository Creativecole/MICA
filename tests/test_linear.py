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
