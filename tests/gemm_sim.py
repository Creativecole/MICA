"""Instruction subset for the BF16 GEMM CPU tests."""

import re
import struct

import numpy as np
import pytest


def _registers(token):
    first, last = map(int, re.findall(r"\d+", token))
    return [f"{token[0]}{i}" for i in range(first, last + 1)]


def simulate(asm, args, buffers, gx, gy, *, double=False, banks=32):
    """Execute four wave64s in lockstep. Values represent exact small BF16 integers."""
    tid = np.arange(256)
    reg = {"s2": gx, "s3": gy, "v0": tid}
    words = 8192 if double else 2048
    lds = np.empty(words * (4 if double else 2), dtype=np.float32)
    written = np.zeros(lds.size // 2, dtype=bool)
    active = None
    pending = 0
    count = 0
    lines = asm.split("gemm_v3_swizzle_db:\n" if double else "gemm_v2_lds_mfma:\n")[1].split("s_endpgm")[0].splitlines()
    code = [line.partition("//")[0].replace(",", " ").split() for line in lines if line.strip()]
    pc = 0

    def read(token):
        return reg[token] if token in reg else int(token, 0)

    def buffer(token, addr):
        lo, hi, size, _ = map(read, _registers(token))
        data = buffers[lo + (hi << 32)]
        assert np.all(addr % 4 == 0) and np.all((0 <= addr) & (addr + 4 <= size))
        return data

    def fragment(token):
        # Each VGPR holds two BF16 elements. Stack the four groups of
        # sixteen lanes along the reduction dimension for each wave.
        packed = np.concatenate([read(r) for r in _registers(token)], axis=1)
        return packed.reshape(4, 4, 16, 4).transpose(0, 2, 1, 3).reshape(4, 16, 16)

    for _ in range(10000):
        if pc == len(code):
            assert not pending
            return count
        op, *args_ = code[pc]
        pc += 1
        if op.endswith(":") or op == "s_nop":
            continue
        if op == "s_waitcnt":
            if "vmcnt(0)" in args_:
                pending = 0
            continue
        if op == "s_barrier":
            assert not pending
            if active is not None:
                written[active*words:(active+1)*words] = False
            if written.any():
                active = count % 2 if double else 0
                assert written[active*words:(active+1)*words].all()
                count += 1
            else:
                assert not double
                active = None
            continue
        dst, *src = args_
        offset = int(src[-1][7:]) if src and src[-1].startswith("offset:") else 0
        if op == "s_load_dwordx2":
            lo, hi = _registers(dst)
            reg[lo], reg[hi] = struct.unpack_from("<II", args, read(src[1]))
        elif op == "s_load_dword":
            reg[dst], = struct.unpack_from("<I", args, read(src[1]))
        elif op in ("s_mov_b32", "v_accvgpr_read_b32", "v_accvgpr_write_b32"):
            reg[dst] = read(src[0])
        elif op == "v_readfirstlane_b32":
            reg[dst] = np.repeat(read(src[0])[::64], 64)
        elif op in ("s_cbranch_scc0", "s_cbranch_scc1", "s_branch"):
            if op == "s_branch" or borrow == (op == "s_cbranch_scc1"):
                pc = code.index([dst + ":"])
        elif op == "buffer_load_dword":
            pending += 1
            assert src[2:] == ["offen", "lds"]
            addr = read(dst) + read(src[1])
            data = buffer(src[0], addr)
            assert np.all(read("m0") % 4 == 0)
            slots = read("m0") // 4 + tid % 64
            assert len(np.unique(slots)) == 256 and not written[slots].any()
            written[slots] = True
            lds.reshape(-1, 2)[slots] = data.reshape(-1, 2)[addr // 4]
        elif op == "ds_read_b64":
            assert active is not None
            addr = read(src[0]) + offset
            assert np.all(addr % 8 == 0) and np.all(addr // (4 * words) == active)
            if double:
                for group in (addr // 4).reshape(-1, banks // 2):
                    assert np.unique(group % banks).size == banks // 2
            lo, hi = _registers(dst)
            reg[lo], reg[hi] = np.split(lds.reshape(-1, 4)[addr // 8], 2, axis=1)
        elif op == "v_mfma_f32_16x16x16_bf16":
            product = fragment(src[0]) @ fragment(src[1]).transpose(0, 2, 1)
            # D[4*g+r,j] is register r of lane 16*g+j.
            assert src[2] == dst
            for r, name in enumerate(_registers(dst)):
                reg[name] = read(name) + product[:, r::4, :].reshape(-1)
        elif op == "buffer_store_dword":
            addr = read(src[0]) + read(src[2]) + offset
            out = buffer(src[1], addr)
            assert np.unique(addr).size == 256 and np.isnan(out[addr // 4]).all()
            out[addr // 4] = read(dst)
        else:
            x, y = map(read, src)
            if op in ("s_mul_i32", "v_mul_i32_i24"):
                reg[dst] = x * y
            elif op in ("v_add_u32", "s_add_u32"):
                reg[dst] = x + y
            elif op == "s_sub_u32":
                reg[dst], borrow = (x - y) & 0xFFFF_FFFF, x < y
            elif op == "s_lshl_b32":
                reg[dst] = x << y
            elif op == "v_lshlrev_b32":
                reg[dst] = y << x
            elif op == "v_lshrrev_b32":
                reg[dst] = y >> x
            elif op == "v_xor_b32":
                reg[dst] = x ^ y
            elif op == "v_and_b32":
                reg[dst] = x & y
            else:
                pytest.fail(f"unmodeled instruction {op}")
    pytest.fail("v2 did not terminate")
