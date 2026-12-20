"""Compare original code objects using a separate, opt-in Python interpreter."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from kernels.decode_gemv import build_decode_gemv, decode_grid
from kernels.gemm_v1_naive import build_gemm_v1_naive, gemm_grid
from kernels.gemm_v3_swizzle_db import build_gemm_v3_swizzle_db, gemm_v3_grid
from kernels.vadd import build_vadd, vadd_grid
from mica import KernelDef, compact_waits, compile, optimize_waits, reencode_text, roundtrip_co
from mica.emu import bf16_bits, emulate_co, fp8_bits
from tools import run_aiter_kernels as aiter, run_emu_diff as mica

FP32_EDGE_X = (
    0x00000000, 0x80000000, 0x3f800000, 0x807fffff, 0x7f800000, 0xff800000,
    0x7fc00042, 0x7f800001, 0x00800000, 0x7f800000, 0x00000000, 0x00000001,
)
FP32_EDGE_Y = (
    0x00000000, 0x80000000, 0x00000000, 0x00000000, 0xff800000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x7f800000, 0x7f800000, 0x00000000,
)
RANDOM_MFMA_MAX_ABS = 1e-4


def metrics(a, b, fmt):
    if a.shape != b.shape or a.dtype != b.dtype or not a.size:
        raise ValueError("incompatible output buffers")
    bits = a.itemsize * 8
    x, y = (v.view(f"u{a.itemsize}").ravel() for v in (a, b))
    diff = np.flatnonzero(x != y)
    result = dict(elements=x.size, exact=x.size - int(diff.size), ratio=1 - diff.size/x.size,
                  first=int(diff[0]) if diff.size else None,
                  first_bits=[int(x[diff[0]]), int(y[diff[0]])] if diff.size else None)
    if fmt == "raw":
        return result
    def floats(v):
        return (v.astype(np.uint32) << 16).view(np.float32) if fmt == "bf16" else v.view(np.float32)
    p, q = floats(x), floats(y)
    finite = np.isfinite(p) & np.isfinite(q)
    delta = np.abs(p[finite].astype(float) - q[finite])
    denom = np.abs(q[finite].astype(float))
    def ordered(v):
        u = v[finite].astype(np.int64)
        sign = 1 << (bits-1)
        return np.where(u >= sign, sign-u, u)
    def classes(v):
        return np.select([np.isnan(v), np.isinf(v), v == 0, np.abs(v) < np.finfo(np.float32).tiny],
                         [1, 2, 3, 4], default=0)
    left, right = classes(p), classes(q)
    boundary = {name: int(np.count_nonzero((x != y) & ((left == i) | (right == i))))
                for i, name in enumerate(["normal", "nan", "infinity", "zero", "subnormal"]) if i}
    nz = denom != 0
    result.update(max_abs=float(delta.max()) if delta.size else None,
                  max_rel=float((delta[nz]/denom[nz]).max()) if nz.any() else None,
                  nonzero_over_zero=int(np.count_nonzero((delta != 0) & ~nz)),
                  max_ulp=int(np.abs(ordered(x)-ordered(y)).max()) if finite.any() else None,
                  boundary_mismatches=boundary)
    return result


def external(directory, image, symbol, grid, args):
    if os.getenv("MICA_THIN_ORACLE") != "1":
        raise RuntimeError("Oracle disabled")
    arrays, packed, hashes = {}, [], {}
    for i, value in enumerate(args):
        if not isinstance(value, np.ndarray):
            packed.append(int(value))
            continue
        name = arrays.setdefault(id(value), f"{i}.npy")
        packed.append(name)
        if name not in hashes:
            np.save(directory/name, value, allow_pickle=False)
            hashes[name] = hashlib.sha256(value).hexdigest()
    (directory/"image.co").write_bytes(image)
    (directory/"job.json").write_text(json.dumps(dict(symbol=symbol, grid=grid, args=packed, buffers=hashes)))
    worker = Path(__file__).resolve().with_name("thin_worker.py")
    try:
        subprocess.run([os.environ["MICA_THIN_PYTHON"], "-I", worker], cwd=directory, check=True,
                       capture_output=True, timeout=240)
        result = json.loads((directory/"result.json").read_text())
    except (OSError, subprocess.SubprocessError) as exc:
        result = dict(status="ERROR", exception=type(exc).__name__, message=str(exc))
    return result, packed, hashes


def _build_vadd_redundant_wait(target):
    base = build_vadd(target=target)

    def body(b):
        x, y, z, n = (b.load_arg(k) for k in ("x", "y", "z", "n"))
        b.wait(x, y, z, n)
        nbytes = b.s("nbytes")
        b.emit("s_lshl_b32", dsts=[nbytes], srcs=[n, 2])
        rx = b.make_buffer_rsrc("rx", x, nbytes)
        ry = b.make_buffer_rsrc("ry", y, nbytes)
        rz = b.make_buffer_rsrc("rz", z, nbytes)
        offset, tid = b.s("base"), b.v("tid")
        b.emit("s_lshl_b32", dsts=[offset], srcs=[b.wgid_x, 8])
        b.emit("v_add_u32", dsts=[tid], srcs=[offset, b.tid_x])
        b.emit("v_lshlrev_b32", dsts=[tid], srcs=[2, tid])
        vx, vy, vz = b.v("vx"), b.v("vy"), b.v("vz")
        b.buffer_load(vx, tid, rx)
        b.buffer_load(vy, tid, ry)
        b.wait_queue("vmcnt", 1)
        b.wait_queue("vmcnt", 0)
        b.emit("v_add_f32", dsts=[vz], srcs=[vx, vy])
        b.buffer_store(vz, tid, rz)
        b.wait_queue("vmcnt", 0)
        b.endpgm()

    return KernelDef(base.name, base.args, body, wgsize=base.wgsize, target=target)


def _output_buf(expected):
    out = np.full(expected.size + mica.GUARD, np.nan, dtype=np.float32)
    out[-mica.GUARD:] = -99999
    return out


def _run_custom(name, target, image, symbol, grid, inputs, scalars, expected, execute, *, extra=None):
    out = _output_buf(expected)
    report = execute(image, symbol=symbol, grid=grid,
                     args=(*(a.copy() for a in inputs), out, *scalars), trace=False)
    cpu = mica.compare(out, expected)
    result = dict(kernel=name, target=target, grid=grid, symbol=symbol,
                  co_sha256=hashlib.sha256(image).hexdigest(),
                  cpu_vs_numpy=cpu, passed=cpu["passed"], report=report)
    if extra:
        result.update(extra)
    return result


def probes():
    """Exercise FP32 edge cases and missing waits independently of normal inputs."""
    for target in ("gfx942", "gfx950"):
        kernel = compile(build_vadd(target=target))
        original = kernel.emit_co()
        listing = roundtrip_co(original)
        x = np.array(FP32_EDGE_X, np.uint32).view(np.float32)
        y = np.array(FP32_EDGE_Y, np.uint32).view(np.float32)
        for op in ("v_add_f32", "v_sub_f32", "v_mul_f32", "v_max_f32", "v_min_f32"):
            changed = listing.assembly.replace("v_add_f32 ", f"{op} ", 1)
            code = reencode_text(changed)
            if len(code) != len(listing.text):
                raise ValueError(f"failed to construct {op} probe")
            image = original[:listing.offset] + code + original[listing.offset+len(code):]
            out = np.full_like(x, 42)
            args = (x, y, out, x.size)
            grid = (1, 1, 1)
            with TemporaryDirectory() as tmp:
                oracle, _, _ = external(Path(tmp), image, kernel.name, grid, args)
                case = dict(target=target, op=op, removed=None, thin=oracle, mica_error=None)
                try:
                    emulate_co(image, symbol=kernel.name, grid=grid, args=args)
                except ValueError as error:
                    case["mica_error"] = str(error)
                if not case["mica_error"] and oracle["status"] == "OK":
                    case["metrics"] = metrics(out, np.load(Path(tmp)/"2.npy", allow_pickle=False), "f32")
                yield case
        for wait in ("vmcnt(0)", "lgkmcnt(0)"):
            changed = listing.assembly.replace(f"s_waitcnt {wait}", "s_nop 0", 1)
            code = reencode_text(changed)
            if len(code) != len(listing.text) or code == listing.text:
                raise ValueError("failed to construct missing wait case")
            image = original[:listing.offset] + code + original[listing.offset+len(code):]
            out = np.full_like(x, 42)
            args = (x, y, out, x.size)
            grid = (1, 1, 1)
            with TemporaryDirectory() as tmp:
                oracle, _, _ = external(Path(tmp), image, kernel.name, grid, args)
                case = dict(target=target, op="v_add_f32", removed=wait, thin=oracle, mica_error=None)
                try:
                    emulate_co(image, symbol=kernel.name, grid=grid, args=args)
                except ValueError as error:
                    case["mica_error"] = str(error)
                case["mica_detected"] = "read before s_waitcnt" in (case["mica_error"] or "")
                case["thin_detected"] = (True if oracle.get("exception") == "RegisterInFlight"
                                         else bool(oracle.get("hazards")) if oracle["status"] == "OK" else None)
                yield case
        yield from _pa_probes(target)
        yield from matrix_probes(target)


def _patch_gemm_probe(target, body, args):
    k = compile(mica.make_case("gemm_v2", target, 7).kernel)
    orig = roundtrip_co(k.emit_co())
    text = reencode_text(f"// {target}\n.text\n{body}\n")
    if len(text) > len(orig.text):
        raise ValueError(f"probe body exceeds host text section ({len(text)} > {len(orig.text)})")
    text += bytes.fromhex("00009fbf") * ((len(orig.text) - len(text)) // 4)
    image = orig.rebuilt[:orig.offset] + text + orig.rebuilt[orig.offset+len(text):]
    with TemporaryDirectory() as tmp:
        oracle, packed, _ = external(Path(tmp), image, k.name, (1, 1, 1), args)
        thin_out = np.load(Path(tmp)/packed[2], allow_pickle=False) if oracle["status"] == "OK" else None
    out = args[2].copy()
    case = dict(target=target, removed=None, thin=oracle, mica_error=None)
    try:
        emulate_co(image, symbol=k.name, grid=(1, 1, 1), args=(args[0].copy(), args[1].copy(), out, *args[3:]))
    except ValueError as error:
        case["mica_error"] = str(error)
    if not case["mica_error"] and thin_out is not None:
        case["metrics"] = metrics(out, thin_out, "raw")
    return case


def _pa_probes(target):
    fp8_vals = np.array([
        0x00000000, 0x80000000, 0x7fc00000, 0xffc00000, 0x7f800001, 0x7f800000, 0xff800000,
        np.float32(240.0).view(np.uint32), np.float32(247.0).view(np.uint32),
        np.float32(248.0).view(np.uint32), np.float32(256.0).view(np.uint32),
        np.float32(-240.0).view(np.uint32), np.float32(-248.0).view(np.uint32),
        np.float32(448.0).view(np.uint32), np.float32(463.0).view(np.uint32),
        np.float32(464.0).view(np.uint32), np.nextafter(np.float32(464.0), np.float32(500.0)).view(np.uint32),
        np.float32(480.0).view(np.uint32), np.float32(-448.0).view(np.uint32),
        np.float32(-464.0).view(np.uint32), np.float32(-480.0).view(np.uint32),
        np.float32(1.0625).view(np.uint32), np.float32(1.1875).view(np.uint32),
        np.float32(1.0/64.0).view(np.uint32), np.float32(-1.0/64.0).view(np.uint32),
        np.float32(1.0/16384.0).view(np.uint32), np.float32(-1.0/16384.0).view(np.uint32),
    ], dtype=np.uint32)
    x_fp8 = np.pad(fp8_vals, (0, 256 - len(fp8_vals))).view(np.float32)
    y_fp8 = np.full(256, 2.0, dtype=np.float32)
    z_u32 = np.zeros(256, dtype=np.uint32)
    for op, suffix in (("v_cvt_pk_fp8_f32", ""), ("v_cvt_pk_fp8_f32_hi", " op_sel:[0,0,1]")):
        body = f"""s_load_dwordx2 s[4:5], s[0:1], 0x0
s_load_dwordx2 s[6:7], s[0:1], 0x8
s_load_dwordx2 s[8:9], s[0:1], 0x10
s_waitcnt lgkmcnt(0)
v_lshlrev_b32 v1, 2, v0
global_load_dword v2, v1, s[4:5]
global_load_dword v3, v1, s[6:7]
s_waitcnt vmcnt(0)
v_mov_b32 v4, 0xdeadbeef
v_cvt_pk_fp8_f32 v4, v2, v3{suffix}
global_store_dword v1, v4, s[8:9]
s_waitcnt vmcnt(0)
s_endpgm"""
        row = _patch_gemm_probe(target, body, (x_fp8, y_fp8, z_u32, 64, 64, 1, 64))
        row["op"] = op
        yield row

        bf8_body = body.replace("v_cvt_pk_fp8_f32", "v_cvt_pk_bf8_f32")
        row = _patch_gemm_probe(target, bf8_body, (x_fp8, y_fp8, z_u32, 64, 64, 1, 64))
        row["op"] = op.replace("fp8", "bf8")
        yield row

    f16_vals = np.array([
        0x0000, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x03ff, 0x0400,
        0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfe01, 0xffff, 0x12343c00,
    ], dtype=np.uint32)
    x_f16 = np.pad(f16_vals, (0, 256 - len(f16_vals)))
    body_f16 = """s_load_dwordx2 s[4:5], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
s_waitcnt lgkmcnt(0)
v_lshlrev_b32 v1, 2, v0
global_load_dword v2, v1, s[4:5]
s_waitcnt vmcnt(0)
v_cvt_f32_f16 v3, v2
global_store_dword v1, v3, s[8:9]
s_waitcnt vmcnt(0)
s_endpgm"""
    row = _patch_gemm_probe(target, body_f16, (x_f16, z_u32.copy(), z_u32.copy(), 64, 64, 1, 64))
    row["op"] = "v_cvt_f32_f16"
    yield row

    # Carry add into 64-bit VGPR pointer with global_load_dword ... off offset:4,
    # plus partial-exec carry-out check (inactive lanes must stay 0 in vcc).
    x_data = (np.arange(256, dtype=np.uint32) * 0x0101_0001 + 0x1234).astype(np.uint32)
    body_global = """s_load_dwordx2 s[4:5], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
s_waitcnt lgkmcnt(0)
v_lshlrev_b32 v1, 2, v0
v_and_b32 v4, 63, v0
v_lshlrev_b32 v4, 2, v4
v_mov_b32 v3, s5
v_add_co_u32 v2, s4, v4
v_addc_co_u32 v3, 0, v3
v_add_u32 v3, -1, v3
v_add_co_u32 v2, 0xfffffff0, v2
v_addc_co_u32 v3, 0, v3
v_add_co_u32 v2, 16, v2
v_addc_co_u32 v3, 0, v3
global_load_dword v5, v[2:3], off offset:4
s_waitcnt vmcnt(0)
s_mov_b64 s[10:11], exec
s_mov_b32 exec_lo, 15
s_mov_b32 exec_hi, 0
v_mov_b32 v7, 1
v_add_co_u32 v6, -1, v7
s_mov_b64 exec, s[10:11]
v_xor_b32 v5, vcc_lo, v5
global_store_dword v1, v5, s[8:9]
s_waitcnt vmcnt(0)
s_endpgm"""
    row = _patch_gemm_probe(target, body_global, (x_data, z_u32.copy(), z_u32.copy(), 64, 64, 1, 64))
    row["op"] = "global_off_carry"
    yield row


def matrix_probes(target):
    """Compare packed matrix inputs with distinct lanes, halves and scale bytes."""
    rng = np.random.default_rng(73)
    setups = []
    for pair in ("bf8_bf8", "fp8_bf8", "bf8_fp8"):
        setups.append((2, f"v_mfma_f32_16x16x32_{pair}", "", ""))
    if target == "gfx950":
        for fmt, width in enumerate((8, 8, 6, 6, 4)):
            mods = f" cbsz:{fmt} blgp:{fmt}" if fmt else ""
            setups.append((width, "v_mfma_f32_16x16x128_f8f6f4", "", mods))
            setups.append((width, "v_mfma_scale_f32_16x16x128_f8f6f4",
                           ", v20, v21 op_sel:[1,0,0] op_sel_hi:[1,1,0]", mods))
    for width, op, selectors, mods in setups:
        # Distinct bytes per lane and register exercise packed FP6 word boundaries.
        x, y = [rng.integers(0, 64, (width, 64, 4), dtype=np.uint8).view(np.uint32).ravel()
                for _ in range(2)]
        loads = []
        for base, sgpr in ((4, 4), (12, 6)):
            for i in range(width):
                off = f" offset:{256*i}" if i else ""
                loads.append(f"global_load_dword v{base+i}, v2, s[{sgpr}:{sgpr+1}]{off}")
        body = """s_load_dwordx2 s[4:5], s[0:1], 0x0
s_load_dwordx2 s[6:7], s[0:1], 0x8
s_load_dwordx2 s[8:9], s[0:1], 0x10
s_waitcnt lgkmcnt(0)
v_lshlrev_b32 v1, 2, v0
v_and_b32 v2, 0xfc, v1
""" + "\n".join(loads) + f"""
s_waitcnt vmcnt(0)
v_mov_b32 v20, 0x807f7e7d
v_mov_b32 v21, 0x7d817f80
s_nop 15
{op} v[24:27], v[4:{3+width}], v[12:{11+width}], 0{selectors}{mods}
s_nop 15
global_store_dword v1, v24, s[8:9]
global_store_dword v1, v25, s[8:9] offset:1024
global_store_dword v1, v26, s[8:9] offset:2048
global_store_dword v1, v27, s[8:9] offset:3072
s_waitcnt vmcnt(0)
s_endpgm"""
        row = _patch_gemm_probe(target, body, (x, y, np.zeros(1024, np.uint32), 64, 64, 1, 64))
        row["op"] = op + selectors + mods
        yield row


def pipeline_probes():
    """Isolate one dependency at a time in a Wave64 kernel with no memory accesses."""
    dpp = "v_mov_b32_dpp v2, v1 dpp_ctrl:0xb1 row_mask:0xf bank_mask:0xf"
    readlane = "v_readfirstlane_b32 s4, v1"
    mfma4_a = "s_nop 15\nv_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0\n"
    mfma8_a = "s_nop 15\nv_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], 0\n"
    mfma4_v = "s_nop 15\nv_mfma_f32_16x16x16_bf16 v[4:7], v[0:1], v[0:1], 0\n"
    mfma4_ov = ("s_nop 15\nv_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], 0\n"
                "s_nop 15\nv_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0\n")
    for target in ("gfx942", "gfx950"):
        kernel = compile(mica.make_case("gemm_v2", target, 7).kernel)
        original = roundtrip_co(kernel.emit_co())
        g942 = target == "gfx942"
        specs = (
            ("VALU_WRITE_VGPR_TO_DPP", "", dpp, 2),
            ("VALU_WRITE_VGPR_TO_MFMA", "", "v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[0:1], 0", 2),
            ("VALU_WRITE_VGPR_TO_READLANE", "", readlane, 1),
            ("MFMA_RAW_TO_VALU", mfma4_a, "v_accvgpr_read v2, a0", 7 if g942 else 8),
            ("MFMA_RAW_TO_VALU", mfma8_a, "v_accvgpr_read v2, a0", 11 if g942 else 12),
            ("MFMA_RAW_TO_MFMA_AB", mfma4_v, "v_mfma_f32_16x16x16_bf16 a[0:3], v[4:5], v[0:1], 0", 7 if g942 else 8),
            ("MFMA_RAW_TO_MFMA_C", mfma4_ov, "v_mfma_f32_32x32x8_bf16 a[0:15], v[0:1], v[0:1], a[0:15]", 5 if g942 else 6),
        )
        for rule, setup, use, required in specs:
            for states in sorted({0, required - 1, required, 16}):
                gap = f"s_nop {states - 1}\n" if states else ""
                body = f"// {target}\n.text\nv_mov_b32 v1, v0\n{setup}{gap}{use}\ns_endpgm"
                text = reencode_text(body)
                text += bytes.fromhex("00009fbf") * ((len(original.text)-len(text)) // 4)
                image = (original.rebuilt[:original.offset] + text
                         + original.rebuilt[original.offset+len(text):])
                args = (*(np.zeros(256, np.float32) for _ in range(3)), 64, 64, 1, 64)
                grid = (1, 1, 1)
                with TemporaryDirectory() as tmp:
                    other, _, _ = external(Path(tmp), image, kernel.name, grid, args)
                report = emulate_co(image, symbol=kernel.name, grid=grid, args=args, trace=True)
                hits = [e["hazard"] for e in report["trace"]["events"] if "hazard" in e]
                detected = (bool(other["hazards"]) if other["status"] == "OK" else
                            True if "wait states after" in other.get("message", "") else None)
                delta = None
                if other["status"] == "OK":
                    match = re.search(r"needs (\d+) more wait states as executed",
                                      " ".join(other.get("hazards", [])))
                    if match and len(hits) == 1:
                        delta = hits[0][1] - int(match[1])
                yield dict(target=target, rule=rule, required=required, wait_states=states,
                           padded=states >= required, mica=hits, thin=other,
                           missing_states_delta=delta,
                           detection_agrees=bool(hits)==detected if detected is not None else None)


def _compare_pair(rows, image, *, symbol, grid, args, trace):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        oracle, packed, hashes = external(root, image, symbol, grid, args)
        row = dict(symbol=symbol, grid=grid, co_sha256=hashlib.sha256(image).hexdigest(),
                   args=packed, buffers=hashes, thin=oracle, outputs={})
        rows.append(row)
        report = emulate_co(image, symbol=symbol, grid=grid, args=args, trace=trace or True)
        events = report["trace"]["events"]
        row["mica_hazards"] = [dict(pc=e["pc"], rule=e["hazard"][0], missing=e["hazard"][1])
                               for e in events if "hazard" in e]
        row["trace_truncated"] = report["trace"]["truncated"]
        if oracle["status"] == "OK":
            if "mhc_seam" in symbol:
                outputs = {3: "f32", 4: "f32", 5: "f32"}
            elif "topksoftmax" in symbol:
                outputs = {0: "raw", 1: "f32"}
            elif "dq_shuffle" in symbol:
                outputs = {1: "raw"}
            elif "a16w8gemm" in symbol:
                outputs = {3: "bf16"}
            elif "pa_bf16" in symbol:
                outputs = {0: "bf16"}
            elif "pa_fp16" in symbol:
                outputs = {0: "raw"}
            else:
                outputs = {2: "f32"}
            row["memory_ok"] = True
            for i, arg in enumerate(args):
                if not isinstance(arg, np.ndarray):
                    continue
                other = np.load(root/packed[i], allow_pickle=False)
                if i in outputs:
                    row["outputs"][str(i)] = metrics(arg[:-64], other[:-64], outputs[i])
                    row["memory_ok"] &= arg[-64:].tobytes() == other[-64:].tobytes()
                else:
                    row["memory_ok"] &= hashlib.sha256(other).hexdigest() == hashes[packed[i]]
        print(symbol, oracle["status"], str(oracle.get("message", ""))[:95], flush=True)
        return report


def random_suite(seed):
    """Compare non-exact random floating-point inputs across all MICA kernels."""
    rng = np.random.default_rng(seed)
    rows = []

    def execute(image, **kwargs):
        return _compare_pair(rows, image, **kwargs)

    refs = []
    for target in ("gfx942", "gfx950"):
        # Non-MFMA FP32 kernels must match bit-for-bit on random floats.
        vadd_case = mica.make_case("vadd", target, seed)
        va, vb = rng.normal(scale=10.0, size=513).astype(np.float32), rng.normal(scale=10.0, size=513).astype(np.float32)
        refs.append((False, _run_custom("vadd_rand", target, compile(vadd_case.kernel).emit_co(),
                                        vadd_case.kernel.name, vadd_case.grid, (va, vb), (va.size,), va + vb, execute)))

        m, n, k = 2, 5, 259
        da, db = rng.normal(size=(m, k)).astype(np.float32), rng.normal(size=(n, k)).astype(np.float32)
        dec = build_decode_gemv(target=target)
        refs.append((False, _run_custom("decode_gemv_rand", target, compile(dec).emit_co(),
                                        dec.name, decode_grid(m, n, k), (da, db), (n, 4*k), da @ db.T, execute)))

        m, n, k = 5, 259, 9
        ga, gb = rng.normal(size=(m, k)).astype(np.float32), rng.normal(size=(k, n)).astype(np.float32)
        g1 = build_gemm_v1_naive(target=target)
        refs.append((False, _run_custom("gemm_v1_rand", target, compile(g1).emit_co(),
                                        g1.name, gemm_grid(m, n, k), (ga, gb), (m, n, k, 4*k, 4*n), ga @ gb, execute)))

        # MFMA kernels may differ in accumulation grouping/rounding; enforce tight bounds and zero NaN/Inf drift.
        m, n, k = 128, 128, 128
        a_f = rng.normal(size=(m, k)).astype(np.float32)
        b_f = rng.normal(size=(n, k)).astype(np.float32)
        names = ["gemm_v2", "gemm_v2_fp16", "gemm_v2_fp8", "gemm_v3", "gemm_v3_plain"]
        if target == "gfx950":
            names.extend(mica.WIDE_KERNELS)
        for name in names:
            if name == "gemm_v3_plain":
                kdef = build_gemm_v3_swizzle_db(target=target, swizzle=False)
                grid, step, dtype = gemm_v3_grid(m, n, k), 128, "bf16"
            else:
                base = mica.make_case(name, target, seed)
                kdef, grid = base.kernel, base.grid
                if name == "gemm_v3":
                    step, dtype = 128, "bf16"
                else:
                    stripped = name.removesuffix("_wide")
                    dtype = stripped.removeprefix("gemm_v2_") if stripped != "gemm_v2" else "bf16"
                    step = 64 if dtype == "fp8" else 32
            if dtype == "fp8":
                ia, ib = fp8_bits(a_f, target), fp8_bits(b_f, target)
            elif dtype == "fp16":
                ia, ib = a_f.astype(np.float16), b_f.astype(np.float16)
            else:
                ia, ib = bf16_bits(a_f), bf16_bits(b_f)
            ref_out = _output_buf(np.zeros((m, n), dtype=np.float32))
            img = compile(kdef).emit_co()
            report = execute(img, symbol=kdef.name, grid=grid,
                             args=(ia.copy(), ib.copy(), ref_out, m, n, k//step, ia.strides[0]), trace=False)
            refs.append((True, dict(kernel=f"{name}_rand", target=target, passed=True, report=report)))

    for row, (is_mfma, ref) in zip(rows, refs, strict=True):
        row["target"] = ref["target"]
        row["name"] = ref["kernel"]
        row["mfma"] = is_mfma
        clean = bool(row["outputs"] and row["memory_ok"] and not row["thin"].get("hazards"))
        if is_mfma:
            row["passed"] = clean and all(
                m["boundary_mismatches"]["nan"] == 0
                and m["boundary_mismatches"]["infinity"] == 0
                and m["max_abs"] is not None
                and m["max_abs"] <= RANDOM_MFMA_MAX_ABS
                for m in row["outputs"].values()
            )
        else:
            row["passed"] = clean and all(
                m["first"] is None and m["max_ulp"] == 0 for m in row["outputs"].values()
            )
    return dict(seed=seed, runs=len(rows), exact=sum(
        all(m["first"] is None for m in r["outputs"].values()) for r in rows if r["outputs"]
    ), passed=all(r["passed"] for r in rows), results=rows)


def suite(cache, seed, include_aiter=True):
    rows = []

    def execute(image, **kwargs):
        return _compare_pair(rows, image, **kwargs)

    refs = [mica.run_case(name, target, seed, execute=execute)
            for target in ("gfx942", "gfx950") for name in mica.KERNELS]
    refs.extend(mica.run_case(name, "gfx950", seed, execute=execute) for name in mica.WIDE_KERNELS)

    rng = np.random.default_rng(seed)
    for target in ("gfx942", "gfx950"):
        # gemm_v1_naive (exact binary fractions)
        m, n, k = 5, 259, 9
        a = rng.integers(-8, 9, (m, k)).astype(np.float32) / 4
        b = rng.integers(-8, 9, (k, n)).astype(np.float32) / 4
        g1 = build_gemm_v1_naive(target=target)
        refs.append(_run_custom("gemm_v1", target, compile(g1).emit_co(),
                                g1.name, gemm_grid(m, n, k), (a, b), (m, n, k, 4*k, 4*n), a @ b, execute))

        # gemm_v3 plain (no XOR swizzle)
        base_v3 = mica.make_case("gemm_v3", target, seed)
        g3p = build_gemm_v3_swizzle_db(target=target, swizzle=False)
        refs.append(_run_custom("gemm_v3_plain", target, compile(g3p).emit_co(),
                                g3p.name, base_v3.grid, base_v3.inputs, base_v3.scalars, base_v3.expected, execute))

        # Scheduled kernels (schedule=True)
        for name in ("gemm_v2", "decode_gemv"):
            case = mica.make_case(name, target, seed)
            kdef = build_decode_gemv(target=target, eager_wait=True) if name == "decode_gemv" else case.kernel
            img = compile(kdef, schedule=True).emit_co()
            refs.append(_run_custom(f"sched_{name}", target, img,
                                    kdef.name, case.grid, case.inputs, case.scalars, case.expected, execute))

        # Wait-optimized rewritten kernels (optimize_waits)
        for name in ("gemm_v2", "decode_gemv"):
            case = mica.make_case(name, target, seed)
            kdef = build_decode_gemv(target=target, eager_wait=True) if name == "decode_gemv" else case.kernel
            opt = optimize_waits(compile(kdef).emit_co())
            refs.append(_run_custom(f"opt_{name}", target, opt.rebuilt,
                                    kdef.name, case.grid, case.inputs, case.scalars, case.expected, execute))

        # Binary-rewritten kernel (compact_waits)
        vcase = mica.make_case("vadd", target, seed)
        uncompacted = compile(_build_vadd_redundant_wait(target)).emit_co()
        compacted = compact_waits(uncompacted)
        before_rt, after_rt = roundtrip_co(uncompacted), roundtrip_co(compacted)
        before_waits = before_rt.assembly.count("s_waitcnt ")
        after_waits = after_rt.assembly.count("s_waitcnt ")
        if not (after_rt.instructions < before_rt.instructions and after_waits < before_waits):
            raise ValueError(f"compact_waits did not shrink {target} vadd")
        refs.append(_run_custom(
            "compact_vadd", target, compacted, vcase.kernel.name,
            vcase.grid, vcase.inputs, vcase.scalars, vcase.expected, execute,
            extra=dict(compaction=dict(before_instrs=before_rt.instructions,
                                       after_instrs=after_rt.instructions,
                                       before_waits=before_waits,
                                       after_waits=after_waits)),
        ))

    local_count = len(refs)
    if include_aiter:
        refs.extend(aiter.run_suite(cache_dir=cache, seed=seed, execute=execute)["results"])
    for index, (row, ref) in enumerate(zip(rows, refs, strict=True)):
        row["suite"] = "mica" if index < local_count else "aiter"
        row["target"] = ref.get("target")
        row["name"] = ref.get("file", ref.get("kernel"))
        if "compaction" in ref:
            row["compaction"] = ref["compaction"]
        row["numpy_passed"] = ref["passed"]
        row["passed"] = bool(row["outputs"] and row["memory_ok"] and ref["passed"]
                             and not row["thin"].get("hazards")
                             and all(m["first"] is None for m in row["outputs"].values()))
    samples = [m for row in rows for m in row["outputs"].values()]
    total = sum(m["elements"] for m in samples)
    matched = sum(m["exact"] for m in samples)
    return dict(seed=seed, elements=total, matching=matched, bit_ratio=matched/total if total else None,
                runs=len(rows), compared=sum(bool(r["outputs"]) for r in rows),
                exact=sum(r["passed"] for r in rows), passed=all(r["passed"] for r in rows), results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--extra-random-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--suite", choices=["all", "mica"], default="all")
    parser.add_argument("--cache", type=Path, default=os.getenv("MICA_AITER_CACHE", "target/aiter"))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("MICA_THIN_ORACLE") != "1" or not os.getenv("MICA_THIN_PYTHON"):
        parser.error("set MICA_THIN_ORACLE=1 and MICA_THIN_PYTHON to the external interpreter")
    result = suite(args.cache, args.seed, args.suite == "all")
    result["random"] = random_suite(args.seed)
    result["extra_random"] = [random_suite(seed) for seed in args.extra_random_seeds]
    result["passed"] &= all(r["passed"] for r in result["extra_random"])
    result["probes"] = list(probes())
    result["pipeline"] = list(pipeline_probes())
    result["passed"] &= result["random"]["passed"]
    result["passed"] &= all(p["detection_agrees"] and bool(p["mica"]) != p["padded"]
                            and p["missing_states_delta"] in (None, 0)
                            for p in result["pipeline"])
    result["passed"] &= all((p["mica_detected"] and p["thin_detected"] is True)
                            if p["removed"]
                            else ("metrics" in p and p["metrics"]["first"] is None)
                            for p in result["probes"])
    # An unsupported launch has no output to compare. Keep strict exit status
    # and report coverage separately from mismatches on completed launches.
    for name in ("mica", "aiter"):
        rows = [r for r in result["results"] if r["suite"] == name]
        result[name + "_summary"] = dict(
            runs=len(rows), compared=sum(bool(r["outputs"]) for r in rows),
            incomplete=sum(not r["outputs"] for r in rows),
            numpy_passed=sum(r["numpy_passed"] for r in rows),
            mismatched=sum(any(m["first"] is not None for m in r["outputs"].values()) for r in rows),
        )
    args.o.parent.mkdir(exist_ok=True, parents=True)
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
