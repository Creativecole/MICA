"""Independent ELF checks, CLI failure modes and AMDGPU LLVM differential tests."""

import os
import re
import shutil
import struct
import subprocess

import pytest

from inference_bench import bench_mi300x as bench
from kernels.vadd import build_vadd
from mica import _native, audit_code_object, compile, roundtrip_co
from mica.audit import main


def sections(data):
    """Read ELF64 section headers without using MICA's reader."""
    shoff, = struct.unpack_from("<Q", data, 40)
    size, count, strings = struct.unpack_from("<HHH", data, 58)
    headers = [struct.unpack_from("<IIQQQQ", data, shoff + i * size) for i in range(count)]
    offset, length = headers[strings][-2:]
    names = data[offset:offset + length]
    return {
        names[name:].split(b"\0", 1)[0].decode(): (addr, off, data[off:off + length])
        for name, _, _, addr, off, length in headers
    }


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_native_elf_load_layout(target):
    kernel = compile(build_vadd(target=target))
    image = kernel.emit_co()
    assert image[7:9] == bytes([64, 3])
    start, = struct.unpack_from("<Q", image, 32)
    size, count = struct.unpack_from("<HH", image, 54)
    assert start == 64 and size == 56 and count == 2
    segments = {kind: fields for kind, *fields in struct.iter_unpack(
        "<IIQQQQQQ", image[start:start + size * count]
    )}
    flags, offset, address, _, filesz, memsz, align = segments[1]
    assert flags == 5 and filesz == memsz and offset + filesz <= len(image)
    assert address % align == offset % align
    sec = sections(image)
    for name in (".text", ".rodata", ".note"):
        addr, off, body = sec[name]
        assert addr - address == off - offset
        assert offset <= off < off + len(body) <= offset + filesz
    assert segments[4][1] == sec[".note"][1]
    assert segments[4][4] == len(sec[".note"][2])
    addr, _, descriptor = sec[".rodata"]
    assert struct.unpack_from("<I", descriptor, 8)[0] == kernel.manifest["kernarg_bytes"] == 32
    assert addr + struct.unpack_from("<q", descriptor, 16)[0] == sec[".text"][0]
    assert kernel.emit_co() == image


@pytest.mark.parametrize("damage", ["offset", "unterminated"])
def test_bad_symbol_names_cannot_silently_hide_kernels(damage):
    blob = bytearray(compile(build_vadd()).emit_co())
    sec = sections(bytes(blob))
    _, start, strings = sec[".strtab"]
    if damage == "offset":
        struct.pack_into("<I", blob, sec[".symtab"][1] + 24, len(strings))
    else:
        blob[start + len(strings) - 1] = 65
    with pytest.raises(ValueError, match="string"):
        audit_code_object(bytes(blob))


def test_bundled_code_object(tmp_path):
    payload = compile(build_vadd()).emit_co()
    name = b"hipv4-amdgcn-amd-amdhsa--gfx942:xnack-"
    header = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<QQQQ", 1, 56 + len(name), len(payload), len(name))
    path = tmp_path / "kernel.co"
    path.write_bytes(header + name + payload)
    assert main([str(path), "--target", "gfx942", "--strict"]) == 0
    assert main([str(path), "--target", "gfx950", "--strict"]) == 2


def test_cli_rejects_incomplete_decode(tmp_path, capsys):
    path = tmp_path / "vadd.co"
    assert main([str(tmp_path), "--strict"]) == 2
    blob = bytearray(compile(build_vadd()).emit_co())
    path.write_bytes(blob)
    assert main([str(path), "--strict"]) == 0
    _, off, _ = sections(bytes(blob))[".text"]
    blob[off:off + 4] = b"\xff" * 4
    path.write_bytes(blob)
    assert main([str(path), "--fail-on-error"]) == 2
    assert main([str(tmp_path), "--strict"]) == 2
    assert "INCOMPLETE" in capsys.readouterr().out
    struct.pack_into("<I", blob, off, 0xBF9F0000)
    path.write_bytes(blob)
    assert main([str(path), "--strict"]) == 2
    struct.pack_into("<Q", blob, 40, 2**64 - 1)
    path.write_bytes(blob)
    assert main([str(path), "--strict"]) == 2
    path.write_bytes(b"invalid")
    assert main([str(path), "--strict"]) == 2
    asm = tmp_path / "bad.s"
    asm.write_text("buffer_load_dword v1, v0, s[4:7], 0 offen\nv_add_f32 v2, v1, v1\ns_endpgm\n")
    assert main([str(asm), "--strict"]) == 1


def test_no_fake_benchmark(capsys):
    with pytest.raises(SystemExit) as exc:
        bench.main([])
    assert exc.value.code == 2
    assert "not implemented" in capsys.readouterr().err


@pytest.fixture(scope="module")
def llvm():
    tools = [shutil.which(name) for name in ("llvm-mc", "llvm-objdump", "ld.lld")]
    if not all(tools) or not all(
        "amdgcn" in subprocess.check_output([tool, "--version"], text=True)
        for tool in tools[:2]
    ):
        if os.environ.get("MICA_REQUIRE_LLVM") == "1":
            pytest.fail("AMDGPU LLVM toolchain missing")
        pytest.skip("requires AMDGPU llvm-mc, llvm-objdump and ld.lld")
    return tools


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("builder", [
    build_vadd, bench.build_decode_gemv, bench.build_gemm_v1_naive,
    bench.build_gemm_v2_lds_mfma, bench.build_gemm_v3_swizzle_db,
])
def test_llvm_equivalence(llvm, builder, target, tmp_path):
    mc, objdump, _ = llvm
    kernel = compile(builder(target=target))
    native = kernel.save_co(tmp_path / "native.co")
    obj = tmp_path / "reference.o"
    subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-filetype=obj",
                    "-o", obj], input=kernel.asm, text=True, check=True)
    ref, actual = sections(obj.read_bytes()), sections(native.read_bytes())
    code = actual[".text"][2]
    assert code == ref[".text"][2]
    # LLVM relocates the entry offset at link time.
    kd, expected = actual[".rodata"][2], ref[".rodata"][2]
    assert kd[:16] + kd[24:] == expected[:16] + expected[24:]
    listing = subprocess.check_output([objdump, "-d", f"--mcpu={target}", native], text=True)
    assert "<unknown>" not in listing
    addresses = [int(v, 16) - actual[".text"][0] for v in re.findall(r"//\s*([0-9a-fA-F]+):", listing)]
    assert addresses == [off for off, _, _ in _native.decode_machine_bytes(code, target)]
    linked = kernel.emit_llvm()
    assert linked[8] == 3
    # Start with the linked ELF, re-encode natively, then cross-check the
    # exported listing with an independent assembler including linker padding.
    result = roundtrip_co(linked)
    assert result.rebuilt == linked
    assembled = subprocess.run(
        [mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-filetype=obj", "-o", "-"],
        input=result.assembly.encode(), capture_output=True, check=True,
    )
    assert sections(assembled.stdout)[".text"][2] == result.text == sections(linked)[".text"][2]
    assert sections(linked)[".text"][2][:len(code)] == code
    reports = audit_code_object(linked)
    assert len(reports) == 1 and reports[0]["decoded_ok"]
    assert reports[0]["mix"]["total"] == len(addresses)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_cli_external_elf(llvm, target, tmp_path):
    """An LLVM-only producer, including a literal and branches in both directions."""
    import sys

    mc, _, linker = llvm
    source = """
.text
.globl probe
.type probe,@function
probe:
    s_mov_b32 s5, 123456
    s_branch .Ldone
.Lloop:
    s_nop 1
    s_cbranch_scc0 .Lloop
.Ldone:
    s_endpgm
.size probe, .-probe
"""
    obj = tmp_path / "probe.o"
    image = tmp_path / "probe.co"
    subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-filetype=obj",
                    "-o", obj], input=source, text=True, check=True)
    subprocess.run([linker, "-shared", obj, "-o", image], check=True)
    listing = tmp_path / "probe.s"
    raw = tmp_path / "probe.bin"
    rebuilt = tmp_path / "rebuilt.co"
    cli = [sys.executable, "-m", "mica.audit"]
    subprocess.run([*cli, "disasm", image, "-o", listing], check=True)
    subprocess.run([*cli, "reencode", listing, "-o", raw], check=True)
    subprocess.run([*cli, "roundtrip", image, "-o", rebuilt], check=True)
    assert raw.read_bytes() == sections(image.read_bytes())[".text"][2]
    assert rebuilt.read_bytes() == image.read_bytes()


def test_zero_size_function_ends_at_next_same_name_symbol():
    image = bytearray(compile(build_vadd()).emit_co())
    sec = sections(bytes(image))
    first = sec[".symtab"][1] + 24
    name, _, _, section, start, length = struct.unpack_from("<IBBHQQ", image, first)
    # Replace the descriptor symbol with a second local function. Both
    # functions have the same name and the first has no recorded size.
    struct.pack_into("<IBBHQQ", image, first, name, 2, 0, section, start, 0)
    struct.pack_into("<IBBHQQ", image, first + 24, name, 2, 0, section, start + length - 4, 4)
    left, right = audit_code_object(bytes(image))
    assert left["mix"]["branch"] == 0
    assert right["mix"]["total"] == right["mix"]["branch"] == 1


def test_unknown_workgroup_has_no_residency():
    image = bytearray(compile(build_vadd()).emit_co())
    key = b".max_flat_workgroup_size"
    assert key in image
    image[image.index(key)] = ord("_")
    report, = audit_code_object(bytes(image))
    assert report["descriptor"] and report["residency"] is None


def test_offload_bundle_roundtrip_and_coverage():
    import struct
    from mica import instruction_coverage, roundtrip_co

    k942 = compile(build_vadd(target="gfx942")).emit_co()
    k950 = compile(build_vadd(target="gfx950")).emit_co()
    entries = [
        (b"hipv4-amdgcn-amd-amdhsa--gfx942", k942),
        (b"hipv4-amdgcn-amd-amdhsa--gfx950", k950),
    ]
    header = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries))
    table_size = sum(8 + 8 + 8 + len(t) for t, _ in entries)
    offset = len(header) + table_size
    table = b""
    payload = b""
    for triple, blob in entries:
        table += struct.pack("<QQQ", offset, len(blob), len(triple)) + triple
        payload += blob
        offset += len(blob)
    bundle = header + table + payload
    rt = roundtrip_co(bundle, target="gfx950")
    assert rt.rebuilt == bundle
    assert rt.target == "gfx950"
    cov = instruction_coverage(bundle, target="gfx942")
    assert cov and all(exact == total for exact, total in cov.values())
