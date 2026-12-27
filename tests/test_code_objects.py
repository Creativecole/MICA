"""Independent ELF checks, CLI failure modes and AMDGPU LLVM differential tests."""

import re
import struct
import subprocess

import pytest

from inference_bench import bench_mi300x as bench
from kernels.vadd import build_vadd
from mica import _native, audit_code_object, compile, roundtrip_co
from mica.audit import main
from tests._llvm import mc_command, require_tool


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
    assert start == 64 and size == 56 and count == 6
    phdrs = list(struct.iter_unpack("<IIQQQQQQ", image[start:start + size * count]))
    loads = [p for p in phdrs if p[0] == 1]
    assert [p[1] for p in loads] == [4, 5, 6]  # PF_R, PF_R|PF_X, PF_R|PF_W
    for _, _, offset, address, _, filesz, memsz, align in loads:
        assert filesz == memsz and offset + filesz <= len(image)
        assert address % align == offset % align
    sec = sections(image)
    for name in (".note", ".dynsym", ".hash", ".dynstr", ".rodata", ".text", ".dynamic"):
        assert name in sec
    # R segment covers .note, .dynsym, .hash, .dynstr, .rodata
    ro_off, ro_addr, ro_sz = loads[0][2], loads[0][3], loads[0][5]
    for name in (".note", ".dynsym", ".hash", ".dynstr", ".rodata"):
        addr, off, body = sec[name]
        assert addr - ro_addr == off - ro_off
        assert ro_off <= off < off + len(body) <= ro_off + ro_sz
    # RX segment covers .text plus 256-byte s_code_end SQC prefetch guard
    rx_off, rx_addr, rx_sz = loads[1][2], loads[1][3], loads[1][5]
    t_addr, t_off, t_body = sec[".text"]
    assert t_off == rx_off and t_addr == rx_addr
    assert rx_sz == len(t_body) + 256
    assert image[t_off + len(t_body):t_off + rx_sz] == bytes.fromhex("00009fbf") * 64
    # RW segment & PT_DYNAMIC cover .dynamic
    rw_off, rw_sz = loads[2][2], loads[2][5]
    dyn_phdr = next(p for p in phdrs if p[0] == 2)
    assert dyn_phdr[2] == rw_off == sec[".dynamic"][1]
    assert dyn_phdr[5] == rw_sz == len(sec[".dynamic"][2])
    # PT_NOTE covers .note
    note_phdr = next(p for p in phdrs if p[0] == 4)
    assert note_phdr[2] == sec[".note"][1]
    assert note_phdr[5] == len(sec[".note"][2])
    # Kernel function symbol has STV_PROTECTED (3) in .dynsym
    _, dynsym_off, _ = sec[".dynsym"]
    _, _, st_other, _, _, _ = struct.unpack_from("<IBBHQQ", image, dynsym_off + 24)
    assert st_other == 3
    addr, _, descriptor = sec[".rodata"]
    assert struct.unpack_from("<I", descriptor, 8)[0] == kernel.manifest["kernarg_bytes"] == 32
    assert struct.unpack_from("<q", descriptor, 16)[0] > 0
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
    return require_tool("llvm-mc"), require_tool("llvm-objdump"), require_tool("ld.lld")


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
    subprocess.run([*mc_command(mc, target), "-filetype=obj",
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
        [*mc_command(mc, target), "-filetype=obj", "-o", "-"],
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
    subprocess.run([*mc_command(mc, target), "-filetype=obj",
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


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("name", ["vadd", "decode_gemv", "decode_gemv_bf16", "decode_gemv_bf16x2", "gemm_v2", "gemm_v3",
                                  "gemm_v2_fp16", "gemm_v2_fp8"])
def test_emulate_llvm_linked_code_object(llvm, target, name):
    from mica.emu import emulate_co
    from tools.run_emu_diff import compare, make_case

    case = make_case(name, target, 29)
    kernel = compile(case.kernel)
    image = kernel.emit_llvm()
    assert sections(image)[".text"][2] == sections(kernel.emit_co())[".text"][2]
    out = case.output()
    emulate_co(image, symbol=kernel.name, grid=case.grid, args=(*case.inputs, out, *case.scalars))
    assert compare(out, case.expected)["passed"]


def assemble_probe(mc, tmp_path, target, asm):
    """Use LLVM instruction bytes with the three-pointer VADD launch layout."""
    obj = tmp_path / "probe.o"
    subprocess.run([*mc_command(mc, target), "-filetype=obj",
                    "-o", obj], input=asm, text=True, check=True)
    code = sections(obj.read_bytes())[".text"][2]
    kernel = compile(build_vadd(target=target, wgsize=64))
    image = bytearray(kernel.emit_co())
    _, start, text = sections(image)[".text"]
    padding = len(text) - len(code) - 4
    assert padding >= 0 and padding % 4 == 0
    image[start:start+len(text)] = code + bytes.fromhex("000080bf") * (padding//4) + text[-4:]
    return kernel, image


def test_wave_mask_branches_and_packed_global_access(llvm, tmp_path):
    import numpy as np
    from mica.emu import emulate_co

    mc, _, _ = llvm
    # Use an independent assembler and a native descriptor with three buffers.
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 16
    s_waitcnt lgkmcnt(0)
    s_mov_b64 s[8:9], exec
    v_cmpx_gt_u32_e64 vcc, 0, v0
    s_cbranch_execz .Lempty
    s_nop 1
.Lempty:
    s_cbranch_vccz .Lzero
    s_nop 2
.Lzero:
    s_mov_b64 exec, s[8:9]
    v_cmpx_gt_u32_e64 vcc, 4, v0
    s_cbranch_execnz .Lactive
    s_nop 3
.Lactive:
    s_cbranch_vccnz .Lread
    s_nop 4
.Lread:
    v_lshlrev_b32 v1, 4, v0
    global_load_dwordx4 v[4:7], v1, s[4:5] offset:16 nt
    s_waitcnt vmcnt(0)
    v_cvt_scalef32_pk_bf16_fp8 v2, v7, 1.0 op_sel:[1,0,0]
    v_dot2_f32_bf16 v2, v2, v2, 0
    v_cvt_pk_bf16_f32 v2, v2, v2
    v_lshlrev_b32 v1, 1, v0
    global_store_short v1, v2, s[6:7]
    s_mov_b64 exec, s[8:9]
    """
    kernel, image = assemble_probe(mc, tmp_path, "gfx950", asm)
    x = np.zeros((5, 16), dtype=np.uint8)
    x[1:, 14] = [0x38, 0x40, 0x44, 0x48]
    x[1:, 15] = 0x38
    y = np.full(5, 0xffff, dtype=np.uint16)
    report = emulate_co(bytes(image), symbol=kernel.name, grid=(1, 1, 1),
                        args=(x, x, y, 4), trace=True)
    np.testing.assert_array_equal(y, [0x4000, 0x40a0, 0x4120, 0x4188, 0xffff])
    assert report["stores"] == 4 and report["loads"] == 16
    events = report["trace"]["events"]
    branches = [e for e in events if e["instruction"].startswith("s_cbranch_")]
    assert len(branches) == 4 and all(e["next_pc"] == e["pc"] + 8 for e in branches)
    assert events[-1]["exec"] == "0xffffffffffffffff"
    assert events[-1]["vcc"] == "0x000000000000000f"


def test_scalar_buffer_load_wait_and_bounds(llvm, tmp_path):
    import numpy as np
    from mica.emu import emulate_co

    mc, _, _ = llvm
    asm = """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_mov_b32 s6, 12
    s_mov_b32 s7, 0x20000
    s_waitcnt lgkmcnt(0)
    s_buffer_load_dwordx4 s[8:11], s[4:7], 0
    s_waitcnt lgkmcnt(0)
    v_mov_b32 v1, s10
    v_mov_b32 v2, s11
    """
    kernel, image = assemble_probe(mc, tmp_path, "gfx942", asm)
    x = np.array([8, 10, 12], dtype=np.uint32)
    launch = dict(symbol=kernel.name, grid=(1, 1, 1), args=(x, x, x, 3), trace=True)
    events = emulate_co(bytes(image), **launch)["trace"]["events"]
    assert events[4]["changes"]["s10"] == ["pending", 12]
    assert events[5]["changes"]["s11"] == ["ready", 0]
    assert events[6]["changes"]["v1"] == ["ready", 12]
    assert events[7]["changes"]["v2"] == ["ready", 0]
    _, kd, _ = sections(image)[".rodata"]
    image[kd+8:kd+12] = bytes(4)
    with pytest.raises(ValueError, match="unsupported launch ABI"):
        emulate_co(bytes(image), **launch)
    image[8] = 4
    with pytest.raises(ValueError, match="incomplete COV4/COV6 argument layout"):
        emulate_co(bytes(image), **launch)


def test_3d_grid_launch_and_trace_group_z(llvm, tmp_path):
    import numpy as np
    from mica.emu import TraceConfig, emulate_co

    mc, _, _ = llvm
    asm = """
    s_load_dwordx2 s[6:7], s[0:1], 16
    s_waitcnt lgkmcnt(0)
    v_mov_b32 v1, s4
    v_lshlrev_b32 v2, 2, v1
    global_store_dword v2, v1, s[6:7]
    s_waitcnt vmcnt(0)
    """
    kernel, image = assemble_probe(mc, tmp_path, "gfx950", asm)
    x = np.zeros(4, dtype=np.uint32)
    out = np.full(4, 99, dtype=np.uint32)
    # XY-only descriptor must reject grid Z > 1.
    with pytest.raises(ValueError, match="grid Z requires workgroup ID Z"):
        emulate_co(bytes(image), symbol=kernel.name, grid=(1, 1, 2), args=(x, x, out, 4))
    # Enable workgroup_ids = [x, y, z] (rsrc2 = 0x384).
    _, kd, _ = sections(image)[".rodata"]
    image[kd + 52 : kd + 56] = (0x384).to_bytes(4, "little")
    report = emulate_co(
        bytes(image),
        symbol=kernel.name,
        grid=(1, 1, 3),
        args=(x, x, out, 4),
        trace=TraceConfig(group=(0, 0), group_z=2, wave=0, lane=0),
    )
    assert out.tolist() == [0, 1, 2, 99]
    events = report["trace"]["events"]
    assert events and all(e["group_z"] == 2 for e in events)


def test_smem_global_load_gpr_idx_neg_fma_and_short_d16(llvm, tmp_path):
    import numpy as np
    from mica.emu import emulate_co

    mc, _, _ = llvm
    asm = """
    s_mov_b64 exec, 1
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[10:11], s[0:1], 16
    s_waitcnt lgkmcnt(0)
    s_load_dword s8, s[4:5], 0
    s_waitcnt lgkmcnt(0)
    s_or_b32 s5, s5, 0x40000
    s_mov_b32 s6, 16
    s_mov_b32 s7, 0x20000
    v_mov_b32 v4, 0xaaaa0000
    buffer_load_short_d16 v4, v0, s[4:7], 0 offen
    s_waitcnt vmcnt(0) expcnt(0)
    v_mov_b32 v1, 2.0
    v_fma_f32 v6, -v1, 4.0, 1.0
    s_mov_b32 s9, 1
    s_set_gpr_idx_on s9, 8
    v_writelane_b32 v6, s8, 0
    s_set_gpr_idx_off
    v_readlane_b32 s12, v7, 0
    v_mov_b32 v8, s12
    global_store_dword v0, v4, s[10:11]
    global_store_dword v0, v8, s[10:11] offset:4
    global_store_dword v0, v6, s[10:11] offset:8
    """
    kernel, image = assemble_probe(mc, tmp_path, "gfx950", asm)
    src = np.array([0x1234, 0x5678, 0, 0], dtype=np.uint16)
    out = np.zeros(4, dtype=np.uint32)
    emulate_co(bytes(image), symbol=kernel.name, grid=(1, 1, 1), args=(src, src, out, 4))
    assert out[0] == 0xaaaa_1234
    assert out[1] == 0x5678_1234
    assert out[2] == int(np.float32(-7.0).view(np.uint32))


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


def test_compact_wait_regions():
    from mica import compact_waits, reencode_text

    image = compile(build_vadd(target="gfx942")).emit_co()
    base = roundtrip_co(image)

    def fixture(body):
        code = reencode_text("// gfx942\n.text\n" + body + "\ns_endpgm\n")
        padded = code + bytes.fromhex("00009fbf") * ((len(base.text) - len(code)) // 4)
        return image[:base.offset] + padded + image[base.offset + len(padded):]

    pair = fixture("s_waitcnt vmcnt(3)\ns_waitcnt vmcnt(1)")
    after = compact_waits(pair)
    assert compact_waits(after) == after
    assert roundtrip_co(after).instructions == 2
    assert "vmcnt(1)" in roundtrip_co(after).assembly
    split = fixture("s_cbranch_scc0 .L8\ns_waitcnt vmcnt(3)\n.L8:\ns_waitcnt vmcnt(1)")
    assert compact_waits(split) == split
    with pytest.raises(ValueError, match="unsupported control flow"):
        compact_waits(fixture("s_setpc_b64 vcc"))


def test_setpc_requires_instruction_boundary():
    import numpy as np
    from mica import reencode_text
    from mica.emu import emulate_co

    kernel = compile(build_vadd(target="gfx942"))
    base = roundtrip_co(kernel.emit_co())

    def run(delta):
        text = reencode_text(f"""// gfx942
.text
s_getpc_b64 s[4:5]
s_add_u32 s4, s4, {delta}
s_setpc_b64 s[4:5]
s_mov_b32 s6, 0x10000
s_endpgm
""")
        padded = text + bytes.fromhex("00009fbf") * ((len(base.text)-len(text))//4)
        image = base.rebuilt[:base.offset] + padded + base.rebuilt[base.offset+len(padded):]
        args = (*(np.zeros(1,np.float32) for _ in range(3)), 1)
        return emulate_co(image, symbol=kernel.name, grid=(1,1,1), args=args, trace=True)

    assert [e["pc"] for e in run(16)["trace"]["events"]] == [0, 4, 8, 20]
    with pytest.raises(ValueError, match="invalid setpc target"):
        run(12)


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("mode", range(4))
def test_fp32_denormal_input_and_output_flags(llvm, tmp_path, target, mode):
    import numpy as np
    from mica.emu import emulate_co

    kernel, image = assemble_probe(llvm[0], tmp_path, target, """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_load_dwordx2 s[8:9], s[0:1], 16
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[4:5]
    global_load_dword v3, v1, s[6:7]
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, v2, v3
    global_store_dword v1, v4, s[8:9]
    s_waitcnt vmcnt(0)
    """)
    _, kd, _ = sections(image)[".rodata"]
    image[kd + 50] = (image[kd + 50] & ~3) | mode
    x = np.tile(np.array([0x00400000, 0x80800000], np.uint32), 32)
    y = np.tile(np.array([2., 0.5], np.float32), 32)
    out = np.zeros_like(x)
    emulate_co(bytes(image), symbol=kernel.name, grid=(1, 1, 1), args=(x, y, out, 64))
    expected = [0x00800000 if mode & 1 else 0, 0x80400000 if mode & 2 else 0x80000000]
    np.testing.assert_array_equal(out, np.tile(expected, 32))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("rounding", range(4))
def test_directed_addition(llvm, tmp_path, target, rounding):
    import numpy as np
    from mica.emu import emulate_co

    kernel, image = assemble_probe(llvm[0], tmp_path, target, """
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dwordx2 s[6:7], s[0:1], 8
    s_load_dwordx2 s[8:9], s[0:1], 16
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[4:5]
    global_load_dword v3, v1, s[6:7]
    s_waitcnt vmcnt(0)
    v_add_f32 v4, v2, v3
    global_store_dword v1, v4, s[8:9]
    s_waitcnt vmcnt(0)
    """)
    _, kd, _ = sections(image)[".rodata"]
    image[kd + 49] = (image[kd + 49] & ~0x30) | (rounding << 4)
    tiny = 2.0**-100
    x = np.tile(np.array([1, -1, 1, 1], np.float32), 16)
    y = np.tile(np.array([tiny, -tiny, -tiny, -1], np.float32), 16)
    out = np.zeros_like(x)
    emulate_co(bytes(image), symbol=kernel.name, grid=(1, 1, 1), args=(x, y, out, 64))
    expected = [0x3f800000 + (rounding == 1), 0xbf800000 + (rounding == 2),
                0x3f800000 - (rounding in (2, 3)), 0x80000000 if rounding == 2 else 0]
    np.testing.assert_array_equal(out.view(np.uint32), np.tile(expected, 16))


def test_mx_operand_widths_and_scale_selectors_match_llvm(llvm, tmp_path):
    from mica import reencode_text

    lines = []
    widths = [8, 8, 6, 6, 4]
    for shape, last in (("16x16x128", 19), ("32x32x64", 31)):
        for a, wa in enumerate(widths):
            for b, wb in enumerate(widths):
                regs = f"v[16:{last}], v[0:{wa-1}], v[8:{7+wb}], 0"
                mods = (f" cbsz:{a}" if a else "") + (f" blgp:{b}" if b else "")
                lines.append(f"v_mfma_f32_{shape}_f8f6f4 {regs}{mods}")
                for lo in range(4):
                    for hi in range(4):
                        sel = f" op_sel:[{lo&1},{lo>>1},0]" if lo else ""
                        sel += f" op_sel_hi:[{hi&1},{hi>>1},0]" if hi else ""
                        lines.append(f"v_mfma_scale_f32_{shape}_f8f6f4 {regs}, v32, v33{sel}{mods}")
    body = "\n".join(lines) + "\n"
    obj = tmp_path / "mx.o"
    subprocess.run([*mc_command(llvm[0], "gfx950"), "-filetype=obj",
                    "-o", obj], input=body, text=True, check=True)
    assert reencode_text("// gfx950\n.text\n" + body) == sections(obj.read_bytes())[".text"][2]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_writelane_m0_selector_constant_bus(target):
    from mica import reencode_text

    prefix = f"// {target}\n.text\n"
    # LLVM 22 llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=<target> --show-encoding
    assert reencode_text(prefix + "v_writelane_b32 v8, s6, m0\n") == bytes.fromhex("08008ad206f80000")
    for operands in ("m0, s6", "s6, s7"):
        with pytest.raises(ValueError, match="constant bus"):
            reencode_text(prefix + f"v_writelane_b32 v8, {operands}\n")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_llvm_paged_and_tiled_variants(llvm, target):
    from kernels import (
        GEMM_V5_PRESETS, GemmV5Config, build_gemm_v5_grouped, build_gemm_v5_tiled,
        build_paged_attention, build_paged_attention_merge,
    )

    cfg = GemmV5Config(tile_m=64, tile_n=64, target=target, input_dtype="fp8")
    cases = [
        build_paged_attention(target=target, head_dim=128, dtype="bf16", split_kv=4),
        build_paged_attention(target=target, head_dim=128, dtype="fp16"),
        build_paged_attention_merge(target=target, head_dim=128, split_kv=4),
        build_gemm_v5_grouped(cfg),
        build_gemm_v5_tiled(cfg),
    ]
    if target == "gfx950":
        cases.extend(build_gemm_v5_tiled(GEMM_V5_PRESETS[name])
                     for name in ("cdna4_32x128_k64", "cdna4_64x128_k64"))
        cases.append(build_gemm_v5_tiled(GemmV5Config(
            tile_m=64, tile_n=64, tile_k=128, target=target, input_dtype="mxfp4",
        )))
    for case in cases:
        kernel = compile(case)
        native = sections(kernel.emit_co())[".text"][2]
        linked = sections(kernel.emit_llvm())[".text"][2]
        assert linked[:len(native)] == native, case.name
