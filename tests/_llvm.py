"""Shared LLVM 22 tool discovery honoring `MICA_REQUIRE_LLVM=1`."""

from __future__ import annotations

import os
import shutil

import pytest


def require_llvm_tools() -> tuple[str, str]:
    """Return `(llvm-mc, ld.lld)` paths; fail if `MICA_REQUIRE_LLVM=1`, else skip."""
    mc = shutil.which("llvm-mc")
    lld = shutil.which("ld.lld")
    if not mc or not lld:
        if os.getenv("MICA_REQUIRE_LLVM") == "1":
            pytest.fail("MICA_REQUIRE_LLVM=1 set but llvm-mc / ld.lld not found on PATH")
        pytest.skip("llvm-mc / ld.lld not installed")
    return mc, lld
