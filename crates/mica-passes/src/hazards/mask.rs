//! Compact bitmask over CDNA physical register files (`s`, `v`, `a`) and hazard operand helpers.

use mica_ir::{Instr, Operand, RegFile};
use mica_isa::asm::{ParsedInstruction, ParsedOperand, RegFile as AsmRegFile};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RegMask {
    s: [u64; 2],
    v: [u64; 4],
    a: [u64; 4],
    special: u8,
}

impl RegMask {
    pub(super) const M0: u8 = 1 << 0;
    pub(super) const VCC: u8 = 1 << 1;
    pub(super) const EXEC: u8 = 1 << 2;
    pub(super) const VCCZ: u8 = 1 << 3;
    pub(super) const EXECZ: u8 = 1 << 4;

    #[inline]
    pub(super) fn insert_phys(&mut self, file: RegFile, idx: u16) {
        let i = usize::from(idx);
        match file {
            RegFile::S if i < 128 => self.s[i / 64] |= 1u64 << (i % 64),
            RegFile::V if i < 256 => self.v[i / 64] |= 1u64 << (i % 64),
            RegFile::A if i < 256 => self.a[i / 64] |= 1u64 << (i % 64),
            _ => {}
        }
    }

    #[inline]
    pub(super) fn insert_special(&mut self, bit: u8) {
        self.special |= bit;
    }

    #[inline]
    pub(super) fn has_special(&self, bit: u8) -> bool {
        (self.special & bit) != 0
    }

    #[inline]
    pub(super) fn has_any_v(&self) -> bool {
        (self.v[0] | self.v[1] | self.v[2] | self.v[3]) != 0
    }

    #[inline]
    pub(super) fn has_any_a(&self) -> bool {
        (self.a[0] | self.a[1] | self.a[2] | self.a[3]) != 0
    }

    #[inline]
    pub(super) fn has_any_s(&self) -> bool {
        (self.s[0] | self.s[1]) != 0
    }

    #[inline]
    pub(crate) fn intersects(&self, other: &Self) -> bool {
        ((self.special & other.special) != 0)
            || ((self.s[0] & other.s[0]) | (self.s[1] & other.s[1])) != 0
            || ((self.v[0] & other.v[0])
                | (self.v[1] & other.v[1])
                | (self.v[2] & other.v[2])
                | (self.v[3] & other.v[3]))
                != 0
            || ((self.a[0] & other.a[0])
                | (self.a[1] & other.a[1])
                | (self.a[2] & other.a[2])
                | (self.a[3] & other.a[3]))
                != 0
    }

    #[inline]
    pub(super) fn intersects_v(&self, other: &Self) -> bool {
        ((self.v[0] & other.v[0])
            | (self.v[1] & other.v[1])
            | (self.v[2] & other.v[2])
            | (self.v[3] & other.v[3]))
            != 0
    }

    #[inline]
    pub(super) fn intersects_a(&self, other: &Self) -> bool {
        ((self.a[0] & other.a[0])
            | (self.a[1] & other.a[1])
            | (self.a[2] & other.a[2])
            | (self.a[3] & other.a[3]))
            != 0
    }

    #[inline]
    pub(super) fn intersects_s(&self, other: &Self) -> bool {
        ((self.s[0] & other.s[0]) | (self.s[1] & other.s[1])) != 0
    }
}

pub(super) fn is_setreg_mnemonic(mnem: &str) -> bool {
    mnem.trim()
        .get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("s_setreg_"))
}

pub(super) fn is_valu_trans_mnemonic(mnem: &str) -> bool {
    let n = mica_isa::op::normalize_mnemonic(mnem);
    n.starts_with("v_exp_")
        || n.starts_with("v_log_")
        || n.starts_with("v_rcp_")
        || n.starts_with("v_rsq_")
        || n.starts_with("v_sqrt_")
        || n.starts_with("v_sin_")
        || n.starts_with("v_cos_")
}

fn parse_u32_lit(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_hwreg_spec(raw: &str) -> (Option<u8>, bool) {
    let inner = raw
        .trim()
        .strip_prefix("hwreg(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(raw.trim());
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() == 1 {
        if let Some(enc) = parse_u32_lit(parts[0]) {
            let id = (enc & 0x3f) as u8;
            let off = (enc >> 6) & 0x1f;
            let size = ((enc >> 11) & 0x1f) + 1;
            return (Some(id), id == 1 && off <= 20 && off + size > 20);
        }
    }
    let id = match parts[0].to_ascii_lowercase().as_str() {
        "hw_reg_mode" | "mode" => Some(1),
        "hw_reg_status" | "status" => Some(2),
        "hw_reg_trapsts" | "trapsts" => Some(3),
        "hw_reg_hw_id" | "hw_id" => Some(4),
        "hw_reg_gpr_alloc" | "gpr_alloc" => Some(5),
        "hw_reg_lds_alloc" | "lds_alloc" => Some(6),
        "hw_reg_ib_sts" | "ib_sts" => Some(7),
        "hw_reg_sh_mem_bases" | "sh_mem_bases" => Some(15),
        "hw_reg_tba_lo" => Some(16),
        "hw_reg_tba_hi" => Some(17),
        "hw_reg_tma_lo" => Some(18),
        "hw_reg_tma_hi" => Some(19),
        "hw_reg_flat_scr_lo" => Some(20),
        "hw_reg_flat_scr_hi" => Some(21),
        "hw_reg_xnack_mask" => Some(22),
        "hw_reg_pops_packer" => Some(25),
        other => parse_u32_lit(other).filter(|&v| v < 64).map(|v| v as u8),
    };
    let vskip = if id == Some(1) {
        match parts.as_slice() {
            [_] => true,
            [_, off] => parse_u32_lit(off).is_none_or(|o| o == 20),
            [_, off, sz, ..] => match (parse_u32_lit(off), parse_u32_lit(sz)) {
                (Some(o), Some(s)) => o <= 20 && o.saturating_add(s) > 20,
                _ => true,
            },
            _ => false,
        }
    } else {
        false
    };
    (id, vskip)
}

pub(super) fn ir_hwreg_info(ins: &Instr) -> (Option<u8>, bool) {
    let norm = mica_isa::op::normalize_mnemonic(&ins.mnemonic);
    if norm.starts_with("s_setreg_") || norm.starts_with("s_getreg_") {
        return match ins.srcs.first() {
            Some(Operand::Named(s)) => parse_hwreg_spec(s),
            Some(Operand::Int(v)) => parse_hwreg_spec(&v.to_string()),
            _ => (None, false),
        };
    }
    (None, false)
}

pub(super) fn asm_hwreg_info(ins: &ParsedInstruction) -> (Option<u8>, bool) {
    let norm = mica_isa::op::normalize_mnemonic(&ins.mnemonic);
    let op = if norm.starts_with("s_setreg_") {
        ins.operands.first()
    } else if norm.starts_with("s_getreg_") {
        ins.operands.get(1)
    } else {
        None
    };
    match op {
        Some(ParsedOperand::Symbol(s) | ParsedOperand::Named(s)) => parse_hwreg_spec(s),
        Some(ParsedOperand::Int(v)) => parse_hwreg_spec(&v.to_string()),
        _ => (None, false),
    }
}

fn wide_store_kind(mnem: &str) -> u8 {
    match mica_isa::op::normalize_mnemonic(mnem) {
        "buffer_store_dwordx3"
        | "buffer_store_dwordx4"
        | "buffer_store_format_xyz"
        | "buffer_store_format_xyzw"
        | "tbuffer_store_format_xyz"
        | "tbuffer_store_format_xyzw" => 1,
        "global_store_dwordx3"
        | "global_store_dwordx4"
        | "flat_store_dwordx3"
        | "flat_store_dwordx4"
        | "scratch_store_dwordx3"
        | "scratch_store_dwordx4" => 2,
        _ => 0,
    }
}

pub(super) fn ir_wide_store_vdata(ins: &Instr, add: fn(&Operand, &mut RegMask)) -> RegMask {
    let mut m = RegMask::default();
    match wide_store_kind(&ins.mnemonic) {
        1 if !matches!(
            ins.srcs.get(3),
            Some(Operand::Phys {
                file: RegFile::S,
                ..
            })
        ) =>
        {
            if let Some(op) = ins.srcs.first() {
                add(op, &mut m);
            }
        }
        2 => {
            if let Some(op) = ins.srcs.get(1) {
                add(op, &mut m);
            }
        }
        _ => {}
    }
    m
}

pub(super) fn asm_wide_store_vdata(
    ins: &ParsedInstruction,
    add: fn(&ParsedOperand, &mut RegMask),
) -> RegMask {
    let mut m = RegMask::default();
    match wide_store_kind(&ins.mnemonic) {
        1 if !matches!(
            ins.operands.get(3),
            Some(ParsedOperand::Reg {
                file: AsmRegFile::S,
                ..
            })
        ) =>
        {
            if let Some(op) = ins.operands.first() {
                add(op, &mut m);
            }
        }
        2 => {
            if let Some(op) = ins.operands.get(1) {
                add(op, &mut m);
            }
        }
        _ => {}
    }
    m
}
