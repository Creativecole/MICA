"""External tool selection must leave native AMDHSA output unchanged."""

import os
import sys
from unittest.mock import patch

import pytest

from kernels.vadd import build_vadd
from mica import compile
from mica.runtime import HipModule
from tests._llvm import mc_command, require_tool


@pytest.mark.parametrize("options", [{}, {"native": True}])
def test_hip_loads_native_without_llvm(options, tmp_path, monkeypatch):
    monkeypatch.setenv("MICA_LLVM_BIN", str(tmp_path))
    kernel = compile(build_vadd(wgsize=192))
    with patch.object(HipModule, "__init__", return_value=None) as load:
        HipModule.from_compiled(kernel, **options)
    load.assert_called_once_with(kernel.emit_co(), kernel.name, 192)


def test_hip_llvm_opt_in_propagates_missing_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("MICA_LLVM_BIN", str(tmp_path))
    kernel = compile(build_vadd())
    with patch.object(HipModule, "__init__", return_value=None) as load:
        with pytest.raises(ValueError, match="llvm-mc"):
            HipModule.from_compiled(kernel, native=False)
    load.assert_not_called()


def test_explicit_directory_never_falls_back(tmp_path, monkeypatch):
    kernel = compile(build_vadd())
    image = kernel.emit_co()
    monkeypatch.setenv("MICA_LLVM_BIN", str(tmp_path))
    with pytest.raises(ValueError, match="llvm-mc"):
        kernel.emit_llvm()
    with pytest.raises(pytest.fail.Exception, match="MICA_LLVM_BIN"):
        require_tool("llvm-mc")
    assert kernel.emit_co() == image


@pytest.mark.skipif(os.name != "posix", reason="executable script fixtures")
@pytest.mark.parametrize("version, target, triple", [
    ("22.1.8", "gfx950", "amdgcn-amd-amdhsa"),
    ("24.0.0git", "gfx942", "amdgpu9.42-amd-amdhsa"),
    ("24.0.0git", "gfx950", "amdgpu9.50-amd-amdhsa"),
])
def test_selected_assembler_and_linker(tmp_path, monkeypatch, version, target, triple):
    tools = tmp_path / "llvm tools"
    tools.mkdir()
    monkeypatch.setenv("MICA_LLVM_BIN", str(tools))
    monkeypatch.setenv("PATH", str(tmp_path))

    def executable(path, script):
        path.write_text(f"#!{sys.executable}\n" + script)
        path.chmod(0o755)

    executable(tmp_path / "clang", "raise SystemExit(0)")
    executable(tmp_path / "ld.lld", "raise SystemExit(0)")
    executable(tools / "llvm-mc", f"""
import sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print("Debian LLVM version {version}\\n  amdgpu - AMDGPU gfx6+")
else:
    Path(sys.argv[-1]).write_text(" ".join(sys.argv[1:3]))
""")
    mc = require_tool("llvm-mc")
    flags = [f"-triple={triple}", f"-mcpu={target}"]
    assert mc_command(mc, target) == [mc, *flags]
    kernel = compile(build_vadd(target=target))
    with pytest.raises(ValueError, match="ld.lld"):
        kernel.emit_llvm()
    executable(tools / "ld.lld", """
import sys
from pathlib import Path
Path(sys.argv[-1]).write_bytes(Path(sys.argv[2]).read_bytes())
""")
    assert kernel.emit_llvm() == " ".join(flags).encode()
    assert f'.amdgcn_target "amdgcn-amd-amdhsa--{target}"' in kernel.asm
