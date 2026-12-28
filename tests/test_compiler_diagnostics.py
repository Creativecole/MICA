"""Diagnostic enrichment must preserve the original compilation failure."""

import pytest

from mica import compile
from mica.compiler import CompileError
from mica.dsl import Args, KernelDef


def _unsupported(b):
    acc = b.a("acc", dwords=4, align=4)
    a = b.v("a", dwords=4, align=4)
    w = b.v("w", dwords=4, align=4)
    b.mfma("v_mfma_f32_16x16x128_f8f6f4", acc, a, w, acc)
    b.endpgm()


@pytest.mark.parametrize("replay", ["same", "valid", "different_error", "exhausted"])
def test_diagnostic_replay_only_adds_locations(replay):
    calls = 0

    def body(b):
        nonlocal calls
        calls += 1
        if calls == 1 or replay == "same":
            _unsupported(b)
        elif replay == "valid":
            b.endpgm()
        elif replay == "different_error":
            b.emit("s_nop", 0)
            _unsupported(b)
        else:
            raise StopIteration

    with pytest.raises(CompileError) as err:
        compile(KernelDef("test", Args(), body, wgsize=64, target="gfx942"))
    diag = err.value.diagnostics[0]
    assert calls == 2
    assert diag["kind"] == "TargetUnsupported" and diag["instr_index"] == 0
    assert (diag["line"] is not None) == (replay == "same")


def test_debug_lines_executes_body_once():
    bodies = iter([_unsupported])
    kernel = KernelDef("test", Args(), lambda b: next(bodies)(b), wgsize=64, target="gfx942")
    with pytest.raises(CompileError) as err:
        compile(kernel, debug_lines=True)
    assert err.value.diagnostics[0]["line"] is not None
