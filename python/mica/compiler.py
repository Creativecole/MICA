"""Python compilation driver delegating all compiler passes to the native Rust core."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Sequence

from mica import _native
from mica.dsl import KernelDef
from mica.emu import TraceConfig, emulate_co


class CompileError(Exception):
    """Raised when the deterministic Rust compiler rejects a kernel with fatal diagnostics."""

    def __init__(self, diagnostics: list[dict[str, Any]]) -> None:
        self.diagnostics = diagnostics
        lines = [
            f"  [{d.get('severity', 'Error')}:{d.get('kind', 'Unknown')}] "
            f"`{d.get('instr_text', '')}`: {d.get('message', '')}"
            for d in diagnostics
        ]
        super().__init__("Kernel compilation refused:\n" + "\n".join(lines))


@dataclass
class CompiledKernel:
    """Immutable compiled kernel artifact returned by [`compile`]."""

    asm: str
    manifest: dict[str, Any]
    diagnostics: list[dict[str, Any]]
    summary: str
    _artifact_json: str

    @property
    def name(self) -> str:
        return str(self.manifest["symbol"])

    @property
    def target(self) -> str:
        return str(self.manifest["target"]).lower()

    def emit_co(self) -> bytes:
        """Emits a self-contained AMDGPU ELF64 `.co` code object via the native Rust codec."""
        return bytes(_native.emit_code_object_bytes(self._artifact_json))

    def emulate(
        self, *, grid: tuple[int, int, int], args: Sequence[Any], trace: TraceConfig | bool = False,
        check_async: bool = False, async_schedules: int = 0, async_seed: int = 0,
    ) -> dict[str, Any]:
        """Execute the emitted machine code on the CPU and return wave and memory counts."""
        return emulate_co(
            self.emit_co(), symbol=self.name, grid=grid, args=args, trace=trace,
            check_async=check_async, async_schedules=async_schedules, async_seed=async_seed,
        )

    def emit_llvm(self) -> bytes:
        """Assemble and link with an AMDGPU-enabled LLVM toolchain on PATH."""
        with TemporaryDirectory(prefix="mica-") as directory:
            asm = self.save_asm(Path(directory) / "kernel.s")
            output = asm.with_suffix(".co")
            _native.assemble_external(asm, output, self.target)
            return output.read_bytes()

    def save_asm(self, path: str | Path) -> Path:
        """Writes the rendered AMDHSA `.s` assembly to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.asm, encoding="utf-8")
        return p

    def save_co(self, path: str | Path) -> Path:
        """Emits and writes the native ELF64 `.co` binary to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.emit_co())
        return p

    def audit(self) -> dict[str, Any]:
        """Runs the standalone Rust static auditor over the rendered assembly."""
        return json.loads(_native.audit_asm_json(self.asm, self.target, self.name))


def compile(
    kernel: KernelDef | Callable[..., KernelDef],
    *,
    insert_hazards: bool = True,
    verify_waits: bool = True,
    schedule: bool = False,
    **kwargs: Any,
) -> CompiledKernel:
    """Compiles a [`KernelDef`] (or kernel generator callable) via the Rust backend."""
    kdef = kernel(**kwargs) if callable(kernel) and not isinstance(kernel, KernelDef) else kernel
    ir_json = json.dumps(kdef.build_ir())
    try:
        artifact_json = _native.compile_program_json(ir_json, insert_hazards, verify_waits, schedule)
    except ValueError as exc:
        raw = str(exc)
        try:
            diags = json.loads(raw)
            if isinstance(diags, list):
                raise CompileError(diags) from None
        except json.JSONDecodeError:
            pass
        raise CompileError([{"severity": "Error", "kind": "CompileError", "message": raw}]) from None

    data = json.loads(artifact_json)
    return CompiledKernel(
        asm=data["asm"],
        manifest=data["manifest"],
        diagnostics=data["diagnostics"],
        summary=data["summary"],
        _artifact_json=artifact_json,
    )
