//! Embedded AMD CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) XML-derived ISA tables.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use serde::Deserialize;

use crate::target::Target;

const GFX942_TABLE_JSON: &str = include_str!("../data/gfx942/isa_table.json");
const GFX950_TABLE_JSON: &str = include_str!("../data/gfx950/isa_table.json");

#[derive(Clone, Debug, Deserialize)]
struct RawTable {
    ops: Vec<RawOpEntry>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RawOpEntry {
    pub(crate) fam: String,
    pub(crate) op: u16,
    pub(crate) mnem: String,
    pub(crate) lit: bool,
    pub(crate) ops: Vec<RawOperand>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RawOperand {
    pub(crate) field: String,
    pub(crate) dwords: u32,
    #[allow(dead_code)]
    pub(crate) out: bool,
    #[allow(dead_code)]
    #[serde(rename = "in")]
    pub(crate) input: bool,
    pub(crate) kind: String,
    #[allow(dead_code)]
    pub(crate) fmt: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Family {
    Sopp,
    Sop1,
    Sopc,
    Sopk,
    Sop2,
    Smem,
    Vop1,
    Vopc,
    Vop2,
    Vop3,
    Vop3Sd,
    Vop3P,
    Vop3PMfma,
    Vop3Px2,
    Ds,
    Mubuf,
    Mtbuf,
    Flat,
    Global,
    Scratch,
}

impl Family {
    pub(crate) fn from_str_tag(s: &str) -> Option<Self> {
        match s {
            "SOPP" => Some(Self::Sopp),
            "SOP1" => Some(Self::Sop1),
            "SOPC" => Some(Self::Sopc),
            "SOPK" => Some(Self::Sopk),
            "SOP2" => Some(Self::Sop2),
            "SMEM" => Some(Self::Smem),
            "VOP1" => Some(Self::Vop1),
            "VOPC" => Some(Self::Vopc),
            "VOP2" => Some(Self::Vop2),
            "VOP3" => Some(Self::Vop3),
            "VOP3SD" => Some(Self::Vop3Sd),
            "VOP3P" => Some(Self::Vop3P),
            "VOP3P_MFMA" => Some(Self::Vop3PMfma),
            "VOP3PX2" => Some(Self::Vop3Px2),
            "DS" => Some(Self::Ds),
            "MUBUF" => Some(Self::Mubuf),
            "MTBUF" => Some(Self::Mtbuf),
            "FLAT" => Some(Self::Flat),
            "GLOBAL" => Some(Self::Global),
            "SCRATCH" => Some(Self::Scratch),
            _ => None,
        }
    }
}

pub(crate) struct TargetTable {
    pub(crate) by_key: HashMap<(Family, u16), RawOpEntry>,
    by_mnem: HashMap<String, Vec<RawOpEntry>>,
    pub(crate) e32_mnems: HashSet<String>,
    mnemonics: HashSet<String>,
}

impl TargetTable {
    fn parse(json: &str) -> Self {
        let raw: RawTable = serde_json::from_str(json).expect("embedded ISA table JSON is valid");
        let mut by_key = HashMap::with_capacity(raw.ops.len());
        let mut by_mnem: HashMap<String, Vec<RawOpEntry>> = HashMap::with_capacity(raw.ops.len());
        let mut e32_mnems = HashSet::new();
        let mut mnemonics = HashSet::with_capacity(raw.ops.len());
        for entry in raw.ops {
            mnemonics.insert(entry.mnem.clone());
            if let Some(fam) = Family::from_str_tag(&entry.fam) {
                if matches!(fam, Family::Vop1 | Family::Vop2 | Family::Vopc) {
                    e32_mnems.insert(entry.mnem.clone());
                }
                by_mnem
                    .entry(entry.mnem.clone())
                    .or_default()
                    .push(entry.clone());
                by_key.insert((fam, entry.op), entry);
            }
        }
        Self {
            by_key,
            by_mnem,
            e32_mnems,
            mnemonics,
        }
    }

    pub(crate) fn get(&self, fam: Family, op: u16) -> Option<&RawOpEntry> {
        self.by_key.get(&(fam, op))
    }
}

pub(crate) fn table_for(target: Target) -> &'static TargetTable {
    static GFX942: OnceLock<TargetTable> = OnceLock::new();
    static GFX950: OnceLock<TargetTable> = OnceLock::new();
    match target {
        Target::Gfx942 => GFX942.get_or_init(|| TargetTable::parse(GFX942_TABLE_JSON)),
        Target::Gfx950 => GFX950.get_or_init(|| TargetTable::parse(GFX950_TABLE_JSON)),
    }
}

pub(crate) fn lookup_entries(target: Target, mnem: &str) -> &'static [RawOpEntry] {
    table_for(target)
        .by_mnem
        .get(mnem)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Operand direction metadata derived from the embedded AMD CDNA XML ISA tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaOperandDir {
    /// Whether the operand position is read as an input.
    pub input: bool,
    /// Whether the operand position is written as an output.
    pub output: bool,
}

/// Look up XML-derived operand `(input, output)` directions for a mnemonic and operand count.
///
/// Matches `_e32`/`_e64`/`_dpp`/`_sdwa` encoding suffixes against the appropriate ISA families and
/// conservatively unions `(input, output)` flags across any remaining matching encodings so no read
/// or write is ever dropped.
pub fn lookup_isa_operand_dirs(
    target: Target,
    mnemonic: &str,
    operand_count: usize,
) -> Option<Vec<IsaOperandDir>> {
    let (base, want_e32, want_e64) = if let Some(b) = mnemonic.strip_suffix("_e32") {
        (b, true, false)
    } else if let Some(b) = mnemonic.strip_suffix("_e64") {
        (b, false, true)
    } else if let Some(b) = mnemonic
        .strip_suffix("_dpp")
        .or_else(|| mnemonic.strip_suffix("_sdwa"))
    {
        (b, true, false)
    } else {
        (mnemonic, false, false)
    };
    let entries = lookup_entries(target, base);
    if entries.is_empty() {
        return None;
    }

    let family_matches = |fam_str: &str| -> bool {
        if want_e32 {
            matches!(fam_str, "VOP1" | "VOP2" | "VOPC")
        } else if want_e64 {
            matches!(fam_str, "VOP3" | "VOP3SD" | "VOP3P")
        } else {
            true
        }
    };

    let mut acc: Option<Vec<IsaOperandDir>> = None;
    for entry in entries {
        if !family_matches(&entry.fam) || entry.ops.len() != operand_count {
            continue;
        }
        let cur: Vec<IsaOperandDir> = entry
            .ops
            .iter()
            .map(|o| IsaOperandDir {
                input: o.input,
                output: o.out,
            })
            .collect();
        match &mut acc {
            None => acc = Some(cur),
            Some(prev) => {
                for (p, c) in prev.iter_mut().zip(&cur) {
                    p.input |= c.input;
                    p.output |= c.output;
                }
            }
        }
    }
    acc
}

/// Returns true if `norm_mnemonic` appears in the official AMD CDNA 3 or CDNA 4 ISA tables.
pub fn is_known_isa_mnemonic(norm_mnemonic: &str) -> bool {
    table_for(Target::Gfx942).mnemonics.contains(norm_mnemonic)
        || table_for(Target::Gfx950).mnemonics.contains(norm_mnemonic)
}

/// Returns true if `norm_mnemonic` exists in CDNA 4 (`gfx950`) only and not CDNA 3 (`gfx942`).
pub fn is_gfx950_only_mnemonic(norm_mnemonic: &str) -> bool {
    table_for(Target::Gfx950).mnemonics.contains(norm_mnemonic)
        && !table_for(Target::Gfx942).mnemonics.contains(norm_mnemonic)
}

/// Returns every canonical mnemonic present in the embedded AMD XML ISA table for `target`.
pub fn known_isa_mnemonics(target: Target) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = table_for(target)
        .mnemonics
        .iter()
        .map(String::as_str)
        .collect();
    out.sort_unstable();
    out
}
