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
