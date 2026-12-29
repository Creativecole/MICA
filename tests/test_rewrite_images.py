"""Binary rewrite isolation across linked kernel symbols and offload members."""

import json
import struct
import subprocess

import pytest

from kernels.vadd import build_vadd
from mica import compile, optimize_binary, optimize_waits, roundtrip_co, verify_equivalence
from mica.audit import main


def _bundle(entries):
    directory = bytearray(b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries)))
    offset = len(directory) + sum(24 + len(name) for name, _ in entries)
    for name, data in entries:
        directory += struct.pack("<QQQ", offset, len(data), len(name)) + name
        offset += len(data)
    return bytes(directory) + b"".join(data for _, data in entries)


def _image(target):
    template = compile(build_vadd(target=target)).emit_co()
    rt = roundtrip_co(template)
    # A redundant wait followed by s_endpgm and standard linker padding.
    body = struct.pack("<II", 0xbf8c0f70, 0xbf810000)
    body += b"\x00\x00\x9f\xbf" * ((len(rt.text) - len(body)) // 4)
    return template[:rt.offset] + body + template[rt.offset + len(rt.text):]


def test_multi_target_bundle(tmp_path, capsys):
    entries = [(b"gfx950", _image("gfx950")), (b"host", b"host object"),
               (b"hipv4-amdgcn-amd-amdhsa--gfx942:xnack-", _image("gfx942"))]
    image = _bundle(entries)
    src, dst = tmp_path / "fat.co", tmp_path / "output.co"
    src.write_bytes(image)
    assert main(["optimize", str(src), "-o", str(dst), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["checks"] == {
        "static_equivalence": "PASS", "cpu_differential": "NOT_RUN",
        "reference": "NOT_RUN", "hardware": "NOT_RUN",
    }
    assert report["equivalence"]["kernels_checked"] == 2
    assert report["target"] == "gfx942,gfx950"
    result = dst.read_bytes()
    assert result == _bundle([(name, data if name == b"host" else optimize_binary(data).rebuilt)
                              for name, data in entries])
    assert result != image
    with pytest.raises(ValueError, match="metadata"):
        verify_equivalence(image, result.replace(b"host object", b"lost object"))
    for arch in ("gfx942", "gfx950"):
        assert roundtrip_co(result, target=arch).instructions == 1


def test_mismatched_or_overlapping_members():
    image = _image("gfx942")
    with pytest.raises(ValueError, match="target"):
        optimize_binary(_bundle([(b"gfx950", image)]))
    bad = bytearray(_bundle([(b"gfx942", image), (b"host", b"abc")]))
    bad[62:70] = bad[32:40]
    with pytest.raises(ValueError, match="overlap"):
        optimize_binary(bytes(bad))


def _linked(tmp_path, target, *, stub="", loader=""):
    from tests._llvm import mc_command, require_llvm_tools

    mc, lld = require_llvm_tools()
    asm = stub + "".join(f"""
.text
.p2align 8
.globl {name}
.type {name},@function
{name}:
    {loader if name == "first" else ""}
    s_waitcnt vmcnt(0)
    v_mov_b32 v1, {value}
    s_endpgm
.size {name}, .-{name}
.rodata
.p2align 6
.amdhsa_kernel {name}
    .amdhsa_accum_offset 4
    .amdhsa_next_free_vgpr 4
    .amdhsa_next_free_sgpr 8
.end_amdhsa_kernel
""" for name, value in (("first", 1), ("second", 2)))
    obj, co = tmp_path / "pair.o", tmp_path / "pair.co"
    subprocess.run([*mc_command(mc, target), "-filetype=obj",
                    "-o", str(obj)], input=asm, text=True, check=True)
    subprocess.run([lld, "-shared", "-o", str(co), str(obj)], check=True)
    return co.read_bytes()


def test_split_dispatch_is_frozen_and_must_target_the_second_entry(tmp_path):
    stub = """
    .text
.Lstub:
    s_mov_b32 s2, s16
    s_mov_b32 s3, s17
    s_mov_b32 s4, s18
    s_getpc_b64 s[6:7]
    s_add_u32 s6, s6, 0x2f0
    s_addc_u32 s7, s7, 0
    s_setpc_b64 s[6:7]
    .rept 56
    s_nop 0
    .endr
    """
    loader = """
    s_load_dwordx2 s[2:3], s[0:1], 0x30
    s_load_dwordx8 s[4:11], s[0:1], 0x38
    s_load_dwordx4 s[12:15], s[0:1], 0x58
    s_waitcnt lgkmcnt(0)
    s_branch .Ltest
    .rept 56
    s_nop 0
    .endr
.Ltest:
    s_cmp_eq_u32 s4, 1
    s_cbranch_scc0 .Lstub
    """
    image = _linked(tmp_path, "gfx950", stub=stub, loader=loader)
    start = roundtrip_co(image).offset
    result = optimize_binary(image)
    assert (result.before_waits, result.after_waits) == (2, 0)
    assert result.rebuilt[:start + 0x208] == image[:start + 0x208]
    assert verify_equivalence(image, result.rebuilt)["kernels_checked"] == 2
    # Corrupt the PC delta, carry, padding, wait and selector independently.
    for offset in (0x14, 0x18, 0x20, 0x118, 0x11c, 0x200, 0x204):
        bad = bytearray(image)
        bad[start + offset] ^= 4
        with pytest.raises(ValueError, match="dispatch prefix"):
            optimize_binary(bytes(bad))
        with pytest.raises(ValueError, match="layout changed"):
            verify_equivalence(image, bytes(bad))


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("optimize", [optimize_binary, optimize_waits])
def test_two_kernel_elf(tmp_path, target, optimize):
    image = _linked(tmp_path, target)
    start = roundtrip_co(image).offset
    opt = optimize(image)
    assert opt.before_waits == 2 and opt.after_waits == 0
    report = verify_equivalence(image, opt.rebuilt)
    assert report["kernels_checked"] == 2 and report["ops_checked"] == 4
    expected = bytearray(image)
    for pos in (start, start + 256):
        expected[pos:pos + 12] = image[pos + 4:pos + 12] + struct.pack("<I", 0xbf9f0000)
    assert opt.rebuilt == expected
    bad = bytearray(expected)
    bad[start + 256:start + 260] = bad[start:start + 4]
    with pytest.raises(ValueError, match="instruction mismatch"):
        verify_equivalence(image, bytes(bad))
    bad = bytearray(image)
    struct.pack_into("<I", bad, start, 0xbf82003f)  # s_branch into the next kernel
    with pytest.raises(ValueError, match="branch"):
        optimize(bytes(bad))
    with pytest.raises(ValueError):
        verify_equivalence(bytes(bad), bytes(bad))


@pytest.mark.parametrize("damage", ["relocation", "overlap", "entry"])
def test_unsafe_layout_never_falls_back_to_whole_text(damage):
    image = bytearray(_image("gfx942"))
    shoff, = struct.unpack_from("<Q", image, 40)
    size, count, strings = struct.unpack_from("<HHH", image, 58)
    table, = struct.unpack_from("<Q", image, shoff + size * strings + 24)
    sections = {}
    for i in range(count):
        h = shoff + i * size
        off, = struct.unpack_from("<I", image, h)
        sections[bytes(image[table + off:]).split(b"\0", 1)[0]] = h
    kd, = struct.unpack_from("<Q", image, sections[b".rodata"] + 24)
    if damage == "entry":
        image[kd + 16] ^= 4
    elif damage == "relocation":
        struct.pack_into("<I", image, sections[b".note"] + 4, 4)
    else:
        struct.pack_into("<Q", image, sections[b".text"] + 24, kd)
    with pytest.raises(ValueError):
        optimize_binary(bytes(image))
    with pytest.raises(ValueError):
        verify_equivalence(bytes(image), bytes(image))


def test_benchmark_analyzes_only_selected_kernel_and_verifies_both(tmp_path, capsys):
    from mica import analyze_binary, simulate_perf
    from mica.binary import benchmark_binary

    image = bytearray(_linked(tmp_path, "gfx942"))
    start = roundtrip_co(image).offset
    # The first kernel has no wait. Only the second can improve.
    image[start:start + 4] = image[start + 4:start + 8]
    image = bytes(image)
    rewritten = optimize_binary(image).rebuilt
    for fn in (analyze_binary, simulate_perf):
        with pytest.raises(ValueError, match="ambiguous"):
            fn(image)
    with pytest.raises(ValueError, match="no matching"):
        analyze_binary(image, symbol="missing")
    first = benchmark_binary(image, rewritten, symbol="first")
    assert first["before"]["metrics"]["instructions"] == 3
    assert first["before"] == first["after"]
    left, right = tmp_path / "left.co", tmp_path / "right.co"
    left.write_bytes(image)
    right.write_bytes(rewritten)
    assert main(["benchmark", str(left), str(right), "--symbol", "second", "--target", "gfx942",
                 "--loop-iters", "2", "--json"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["symbol"] == "second" and second["equivalence"]["kernels_checked"] == 2
    assert second["before"]["metrics"]["instructions"] == 3
    assert second["after"]["metrics"]["instructions"] == 2
    for side, count in (("before", 3), ("after", 2)):
        run = second["perf_sim"][side]
        assert run["loop_iters"] == 2
        assert run["issued_instructions"] == count * run["waves_per_simd"]
    bad = bytearray(rewritten)
    bad[start:start+4] = image[start+260:start+264]
    with pytest.raises(ValueError, match="instruction mismatch"):
        benchmark_binary(image, bytes(bad), symbol="second")


def test_bundle_profile_requires_unique_target_and_symbol(tmp_path):
    from mica import BinaryProfile, simulate_perf_timeline
    from mica.binary import benchmark_binary

    image = _bundle([(t.encode(), _linked(tmp_path, t)) for t in ("gfx942", "gfx950")])
    result = optimize_binary(image)
    for options in ({}, dict(target="gfx950"), dict(symbol="second")):
        with pytest.raises(ValueError, match="ambiguous"):
            BinaryProfile(image, **options)
    opts = dict(target="gfx950", symbol="second")
    report = benchmark_binary(image, result.rebuilt, **opts, include_timeline=True)
    assert report["target"] == "gfx950" and report["symbol"] == "second"
    assert report["equivalence"]["kernels_checked"] == 4
    assert report["perf_timeline"]["before"] == simulate_perf_timeline(image, **opts)
    with pytest.raises(ValueError, match="target mismatch"):
        BinaryProfile(_image("gfx942"), target="gfx950")


def test_trace_view_selects_one_bundle_kernel(tmp_path):
    from tools import trace_view

    path = tmp_path / "pair.bundle"
    path.write_bytes(_bundle([(t.encode(), _linked(tmp_path, t)) for t in ("gfx942", "gfx950")]))
    out = tmp_path / "trace.html"
    assert trace_view.main(["--pipeline", str(path), "--target", "gfx942", "--symbol", "second",
                            "-o", str(out)]) == 0
    capture, = json.loads(out.read_text().split('id="data">')[1].split("</script>")[0])
    assert capture["kernel"] == "second" and capture["target"] == "gfx942"
    assert capture["pipeline"]["before"]["summary"]["completed"]
