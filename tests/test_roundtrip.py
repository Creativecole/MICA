"""Native round trips start from ELF bytes alone."""

import json
import struct

import pytest

from mica import compile
from mica.audit import main
from test_code_objects import bench, build_vadd, sections


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize("builder", [
    build_vadd, bench.build_decode_gemv, bench.build_gemm_v1_naive,
    bench.build_gemm_v2_lds_mfma, bench.build_gemm_v3_swizzle_db,
])
def test_native_reassembly(builder, target, monkeypatch):
    from mica import roundtrip_co, reencode_text

    image = compile(builder(target=target)).emit_co()
    monkeypatch.setenv("PATH", "")
    result = roundtrip_co(image)
    text = sections(image)[".text"][2]
    assert result.target == target and result.text == text
    assert result.rebuilt == image
    assert reencode_text(result.assembly) == text
    assert result.instructions > 0 and ".long" not in result.assembly
    if builder != build_vadd:
        assert ".L" in result.assembly and ":\n" in result.assembly
    assert "s_endpgm" in result.assembly


def test_cli_outputs(tmp_path, capsys):
    path, listing, rebuilt = (tmp_path / p for p in ("a.co", "a.s", "b.co"))
    image = compile(bench.build_decode_gemv(target="gfx950")).emit_co()
    path.write_bytes(image)
    assert main(["disasm", str(path), "-o", str(listing)]) == 0
    assert "ds_bpermute_b32" in listing.read_text()
    assert main(["roundtrip", str(path), "--json", "-o", str(rebuilt)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["target"] == "gfx950" and report["verified"]
    assert report["text_bytes"] == len(sections(image)[".text"][2])
    assert rebuilt.read_bytes() == image
    raw = tmp_path / "a.bin"
    path.unlink()
    assert main(["reencode", str(listing), "-o", str(raw)]) == 0
    assert raw.read_bytes() == sections(image)[".text"][2]
    path.write_bytes(image)
    assert main(["roundtrip", str(path), "--target", "gfx942"]) == 2
    assert main(["disasm", str(path), "-o", str(path)]) == 2
    assert path.read_bytes() == image


@pytest.mark.parametrize("word,reason", [
    (0xbf82fffe, "branch"),  # before .text
    (0xbf820001, "branch"),  # patched below to jump into a literal
    (0xbf810001, "mismatch"),  # discarded noncanonical s_endpgm bits
    (0xffffffff, "encoding"),
])
def test_refuse_inexact_text(tmp_path, capsys, word, reason):
    image = bytearray(compile(build_vadd()).emit_co())
    _, off, code = sections(image)[".text"]
    if word == 0xbf82fffe:
        struct.pack_into("<I", image, off, word)
    elif word == 0xbf820001:
        struct.pack_into("<III", image, off, word, 0xbe8000ff, 123456)
    else:
        struct.pack_into("<I", image, off + len(code) - 4, word)
    path, output = tmp_path / "bad.co", tmp_path / "out.co"
    path.write_bytes(image)
    assert main(["roundtrip", str(path), "-o", str(output)]) != 0
    assert reason in capsys.readouterr().err.lower()
    assert not output.exists()


def test_malformed_or_empty_text():
    from mica import roundtrip_co

    image = bytearray(compile(build_vadd()).emit_co())
    with pytest.raises(ValueError):
        roundtrip_co(image[:50])
    shoff, = struct.unpack_from("<Q", image, 40)
    shentsize, shnum = struct.unpack_from("<HH", image, 58)
    for idx in range(shnum):
        flags, = struct.unpack_from("<Q", image, shoff + idx * shentsize + 8)
        if flags & 4:  # SHF_EXECINSTR (.text)
            struct.pack_into("<Q", image, shoff + idx * shentsize + 32, 0)
    with pytest.raises(ValueError, match="text"):
        roundtrip_co(image)

def test_listing_is_the_only_encoding_input():
    from mica import reencode_text

    asm = "// gfx942\n.text\ns_nop 1\ns_endpgm\n"
    assert reencode_text(asm) == struct.pack("<II", 0xbf800001, 0xbf810000)
    assert reencode_text(asm.replace("nop 1", "nop 2")) != reencode_text(asm)
    for invalid in [asm + ".long 0\n", asm.replace("nop 1", "nop 99"), asm.replace("gfx942", "gfx999")]:
        with pytest.raises(ValueError):
            reencode_text(invalid)
