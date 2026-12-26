"""Independent reference tools for the AMDGPU differential tests."""

from functools import cache
import os
import re
import shutil
import subprocess

import pytest


def _unavailable(reason: str) -> None:
    if os.getenv("MICA_REQUIRE_LLVM") == "1" or os.getenv("MICA_LLVM_BIN"):
        pytest.fail(reason)
    pytest.skip(reason)


@cache
def _version(path: str) -> str:
    return subprocess.check_output([path, "--version"], text=True)


def require_tool(name: str) -> str:
    directory = os.getenv("MICA_LLVM_BIN")
    path = shutil.which(name, path=directory or None)
    if not path:
        _unavailable(f"{name} missing from {'MICA_LLVM_BIN' if directory else 'PATH'}")
    if name in ("llvm-mc", "llvm-objdump") and not re.search(
        r"^\s*(amdgcn|amdgpu)\s+-", _version(path), re.MULTILINE
    ):
        _unavailable(f"{name} lacks AMDGPU support")
    return path


def require_llvm_tools() -> tuple[str, str]:
    return require_tool("llvm-mc"), require_tool("ld.lld")


def mc_command(mc: str, target: str) -> list[str]:
    major = re.search(r"LLVM version (\d+)\.", _version(mc))
    triple = "amdgcn-amd-amdhsa"
    if major and int(major[1]) >= 24:
        arch = {"gfx942": "9.42", "gfx950": "9.50"}[target]
        triple = f"amdgpu{arch}-amd-amdhsa"
    return [mc, f"-triple={triple}", f"-mcpu={target}"]
