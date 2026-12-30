//! Independent rewrite equivalence verifier over CFG, dependency DAG, and hazards.
//!
//! Uses `equiv_indep` (backed by AMD XML ISA operand directions and an independent conservative
//! alias checker) with zero shared dependency/alias code from the optimizer passes.

use std::collections::HashMap;

use mica_isa::{
    asm::{ParsedInstruction, ParsedMod, ParsedOperand},
    lookup_op, parse_asm, AsmItem, OpClass, Target,
};
use serde::{Deserialize, Serialize};

use super::{
    equiv_alias::{indep_block_memory, indep_may_alias},
    equiv_indep::{indep_kernarg_unmodified, indep_rw},
};
use crate::{
    flow,
    hazards::{audit_flow_hazards, audit_flow_hazards_clean},
    waitcnt::{verify_flow_waits, verify_flow_waits_clean},
};

/// Structured report from independent binary rewrite equivalence verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivalenceReport {
    /// Whether all CFG, instruction, dependency, and audit checks passed.
    pub verified: bool,
    /// Distinct architectures in the image, in sorted order.
    pub target: String,
    /// Number of independently checked kernel slices.
    pub kernels_checked: usize,
    /// Verification scope identifier (`"cfg+dependency-dag+audit"`).
    pub scope: String,
    /// Number of basic blocks checked.
    pub blocks_checked: usize,
    /// Total non-sync instructions checked.
    pub ops_checked: usize,
    /// Sound dependency edges verified across original and candidate blocks.
    pub dep_edges_checked: usize,
    /// Non-sync instructions whose relative slot changed within their basic block.
    pub reordered_ops: usize,
    /// Pure/linear instructions moved across basic-block boundaries (LICM, superblock, sink).
    #[serde(default)]
    pub cross_block_moves: usize,
    /// Wait instructions before rewriting.
    pub waits_before: usize,
    /// Wait instructions after rewriting.
    pub waits_after: usize,
    /// `s_nop` instructions before rewriting.
    pub nops_before: usize,
    /// `s_nop` instructions after rewriting.
    pub nops_after: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PendingMemBits(u16);

impl PendingMemBits {
    const DS_WRITE: u16 = 1 << 0;
    const DS_READ: u16 = 1 << 1;
    const SMEM_READ: u16 = 1 << 2;
    const SMEM_STORE: u16 = 1 << 3;
    const SMEM_SCRATCH_READ: u16 = 1 << 4;
    const SMEM_SCRATCH_STORE: u16 = 1 << 5;
    const DMA: u16 = 1 << 6;
    const VMEM_STORE: u16 = 1 << 7;
    const VMEM_LOAD: u16 = 1 << 8;
    const SCRATCH_STORE: u16 = 1 << 9;
    const SCRATCH_LOAD: u16 = 1 << 10;
    const ALL_LGKM: u16 = Self::DS_WRITE
        | Self::DS_READ
        | Self::SMEM_READ
        | Self::SMEM_STORE
        | Self::SMEM_SCRATCH_READ
        | Self::SMEM_SCRATCH_STORE;
    const ALL_VM: u16 =
        Self::DMA | Self::VMEM_STORE | Self::VMEM_LOAD | Self::SCRATCH_STORE | Self::SCRATCH_LOAD;

    #[inline]
    fn join(&self, other: &Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    fn apply_drain(&mut self, drain_lgkm0: bool, drain_vm0: bool) {
        if drain_lgkm0 {
            self.0 &= !Self::ALL_LGKM;
        }
        if drain_vm0 {
            self.0 &= !Self::ALL_VM;
        }
    }

    #[inline]
    fn dropped(orig: Self, cand: Self, mask: u16) -> bool {
        (cand.0 & !orig.0 & mask) != 0
    }

    fn apply_instr(&mut self, ins: &ParsedInstruction, class: Option<OpClass>, kernarg_ok: bool) {
        let mnem = ins.mnemonic.as_str();
        if is_mem_fence(ins) {
            return;
        }
        if mnem.starts_with("flat_") {
            match class {
                Some(OpClass::VmemLoad) => self.0 |= Self::VMEM_LOAD | Self::DS_READ,
                Some(OpClass::VmemStore) => self.0 |= Self::VMEM_STORE | Self::DS_WRITE,
                _ => {}
            }
            return;
        }
        match class {
            Some(OpClass::DsWrite) => self.0 |= Self::DS_WRITE,
            Some(OpClass::DsRead) if !is_ds_meta(mnem) => self.0 |= Self::DS_READ,
            Some(OpClass::VmemLdsDma) => self.0 |= Self::DMA,
            Some(OpClass::VmemStore) => self.0 |= Self::VMEM_STORE,
            Some(OpClass::VmemLoad) => self.0 |= Self::VMEM_LOAD,
            Some(OpClass::ScratchStore) => self.0 |= Self::SCRATCH_STORE,
            Some(OpClass::ScratchLoad) => self.0 |= Self::SCRATCH_LOAD,
            Some(OpClass::Smem) => {
                if mnem.starts_with("s_scratch_store_") {
                    self.0 |= Self::SMEM_SCRATCH_STORE;
                } else if mnem.starts_with("s_scratch_load_") {
                    self.0 |= Self::SMEM_SCRATCH_READ;
                } else if is_smem_store(mnem) {
                    self.0 |= Self::SMEM_STORE;
                } else if is_smem_load(mnem) && !(kernarg_ok && is_kernarg_sload(ins)) {
                    self.0 |= Self::SMEM_READ;
                }
            }
            _ => {}
        }
    }
}

fn is_mem_fence(ins: &ParsedInstruction) -> bool {
    let mnem = ins.mnemonic.as_str();
    matches!(mnem, "buffer_inv" | "buffer_wbl2" | "s_icache_inv")
        || mnem.starts_with("s_dcache_")
        || mnem.starts_with("s_atc_probe")
        || mnem.starts_with("ds_gws_")
}

fn is_ds_meta(mnem: &str) -> bool {
    matches!(
        mnem,
        "ds_bpermute_b32" | "ds_permute_b32" | "ds_swizzle_b32" | "ds_nop"
    )
}

fn is_smem_store(mnem: &str) -> bool {
    mnem.starts_with("s_store_")
        || mnem.starts_with("s_buffer_store_")
        || mnem.starts_with("s_atomic_")
        || mnem.starts_with("s_buffer_atomic_")
}

fn is_smem_load(mnem: &str) -> bool {
    mnem.starts_with("s_load_") || mnem.starts_with("s_buffer_load_")
}

fn is_kernarg_sload(ins: &ParsedInstruction) -> bool {
    ins.mnemonic.starts_with("s_load_")
        && matches!(
            ins.operands.get(1),
            Some(ParsedOperand::Reg {
                file: mica_isa::asm::RegFile::S,
                start: 0,
                count: 2
            })
        )
}

#[derive(Clone, Debug)]
pub(super) struct NormBlock {
    pub(super) ops: Vec<ParsedInstruction>,
    pub(super) norm_text: Vec<String>,
    pub(super) succs: Vec<usize>,
    pub(super) pending: Vec<PendingMemBits>,
}

fn is_sync(ins: &ParsedInstruction) -> bool {
    matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "s_code_end")
        && !has_raw_or_exp_wait(ins)
}

fn is_terminator(ins: &ParsedInstruction) -> bool {
    matches!(
        lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|s| s.class),
        Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm)
    )
}

fn strip_comment(text: &str) -> &str {
    text.split("//").next().unwrap_or(text).trim()
}

type ClauseBundles = Vec<(i64, Vec<String>)>;

fn extract_clause_bundles(instrs: &[flow::Instruction]) -> Result<ClauseBundles, String> {
    let mut bundles = Vec::new();
    for (i, ins) in instrs.iter().enumerate() {
        if ins.mnemonic == "s_clause" {
            let count = match ins.operands.first() {
                Some(ParsedOperand::Int(n)) if *n >= 0 => *n,
                _ => return Err(format!("invalid s_clause operand in `{}`", ins.text)),
            };
            let take_n = (count as usize) + 1;
            let body: Vec<String> = instrs
                .iter()
                .skip(i + 1)
                .take(take_n)
                .map(|b| strip_comment(&b.text).to_owned())
                .collect();
            if body.len() != take_n {
                return Err(format!(
                    "truncated s_clause {count} bundle at end of kernel"
                ));
            }
            bundles.push((count, body));
        }
    }
    Ok(bundles)
}

fn has_raw_or_exp_wait(ins: &ParsedInstruction) -> bool {
    if ins.mnemonic != "s_waitcnt" {
        return false;
    }
    if !ins.operands.is_empty() || ins.mods.is_empty() {
        return true;
    }
    ins.mods.iter().any(|m| match m {
        ParsedMod::WaitCount { counter, .. } => counter == "expcnt",
        _ => true,
    })
}

fn wait_drains_vm0(ins: &ParsedInstruction) -> bool {
    ins.mnemonic == "s_waitcnt" && ins.wait_counts().0 == Some(0)
}

fn wait_drains_lgkm0(ins: &ParsedInstruction) -> bool {
    ins.mnemonic == "s_waitcnt" && ins.wait_counts().1 == Some(0)
}

#[derive(Default)]
struct RawBlock {
    label: Option<String>,
    ops: Vec<ParsedInstruction>,
    waits_before: Vec<Vec<(bool, bool)>>,
    waits_tail: Vec<(bool, bool)>,
}

struct Normalized {
    blocks: Vec<NormBlock>,
    kernarg_ok: bool,
    waits: usize,
    nops: usize,
}

fn parse_normalized_cfg(
    items: impl Iterator<Item = AsmItem>,
    target: Target,
) -> Result<Normalized, String> {
    let mut raw_blocks: Vec<RawBlock> = Vec::new();
    let mut cur = RawBlock::default();
    let mut pending_waits: Vec<(bool, bool)> = Vec::new();
    let mut waits = 0usize;
    let mut nops = 0usize;
    let mut saw_endpgm = false;
    let mut ended = false;
    let mut closed_tail = false;

    for item in items {
        match item {
            AsmItem::Directive { .. } => continue,
            AsmItem::Label { name, .. } => {
                ended = false;
                closed_tail = false;
                // Keep label-delimited sync-only spans as explicit empty blocks so drains inside
                // a wait-only branch arm never leak onto merge predecessors.
                if cur.label.is_some() || !cur.ops.is_empty() || !pending_waits.is_empty() {
                    cur.waits_tail.append(&mut pending_waits);
                    raw_blocks.push(std::mem::take(&mut cur));
                }
                cur.label = Some(name);
            }
            AsmItem::Instruction(ins) => {
                if ins.mnemonic == "s_code_end" && closed_tail {
                    continue;
                }
                if ended
                    || ins.mnemonic.contains("pc_")
                    || ins.mnemonic.starts_with("s_call")
                    || ins.mnemonic.starts_with("s_rfe")
                {
                    return Err(format!("unsupported control flow at {}", ins.text));
                }
                if ins.mnemonic == "s_waitcnt" {
                    waits += 1;
                    pending_waits.push((wait_drains_lgkm0(&ins), wait_drains_vm0(&ins)));
                    // Preserve opaque waits as DAG fences, including their block and position.
                    if !has_raw_or_exp_wait(&ins) {
                        continue;
                    }
                }
                if ins.mnemonic == "s_nop" {
                    nops += 1;
                    continue;
                }
                ended = ins.mnemonic == "s_endpgm";
                closed_tail = ended || ins.mnemonic == "s_branch";
                if ended {
                    saw_endpgm = true;
                }
                let is_term = is_terminator(&ins);
                cur.waits_before.push(std::mem::take(&mut pending_waits));
                cur.ops.push(ins);
                if is_term {
                    raw_blocks.push(std::mem::take(&mut cur));
                }
            }
        }
    }
    if cur.label.is_some() || !cur.ops.is_empty() || !pending_waits.is_empty() {
        cur.waits_tail.append(&mut pending_waits);
        raw_blocks.push(cur);
    }
    if !saw_endpgm || !closed_tail {
        return Err("expected terminal s_endpgm".into());
    }

    let mut label_to_block: HashMap<String, usize> = HashMap::new();
    for (bid, rb) in raw_blocks.iter().enumerate() {
        if let Some(name) = &rb.label {
            label_to_block.insert(name.clone(), bid);
        }
    }

    let n_blocks = raw_blocks.len();
    let mut blocks = Vec::with_capacity(n_blocks);
    for (bid, rb) in raw_blocks.iter_mut().enumerate() {
        let mut succs = Vec::new();
        let mut norm_text = Vec::with_capacity(rb.ops.len());
        for (k, ins) in rb.ops.iter().enumerate() {
            let is_branch = lookup_op(&ins.mnemonic, ins.has_lds_mod())
                .is_some_and(|op| op.class == OpClass::Branch);
            let text = if is_branch {
                let Some(ParsedOperand::Symbol(sym)) = ins.operands.first() else {
                    return Err(format!(
                        "unsupported non-symbolic or indirect branch `{}`",
                        ins.text
                    ));
                };
                let &dest_bid = label_to_block
                    .get(sym)
                    .ok_or_else(|| format!("unresolved branch target `{sym}`"))?;
                if k + 1 == rb.ops.len() {
                    succs.push(dest_bid);
                }
                format!("{} @B{dest_bid}", ins.mnemonic)
            } else {
                strip_comment(&ins.text).to_owned()
            };
            norm_text.push(text);
        }
        let falls_through = match rb.ops.last() {
            None => true,
            Some(last) => {
                let class = lookup_op(&last.mnemonic, last.has_lds_mod()).map(|o| o.class);
                class != Some(OpClass::Endpgm) && last.mnemonic != "s_branch"
            }
        };
        if falls_through && bid + 1 < n_blocks {
            succs.push(bid + 1);
        }
        let n_ops = rb.ops.len();
        blocks.push(NormBlock {
            ops: std::mem::take(&mut rb.ops),
            norm_text,
            succs,
            pending: vec![PendingMemBits::default(); n_ops],
        });
    }

    let kernarg_ok = blocks
        .iter()
        .all(|b| indep_kernarg_unmodified(&b.ops, target));
    // Compute CFG reachability from block 0 so dead blocks after mid-function `s_endpgm`
    // cannot poison pending-memory dataflow on live blocks.
    let mut reachable = vec![false; n_blocks];
    if n_blocks > 0 {
        let mut stack = vec![0usize];
        reachable[0] = true;
        while let Some(u) = stack.pop() {
            for &v in &blocks[u].succs {
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    // Forward OR-join dataflow tracking pending RAW/WAR/WAW memory operations across the CFG.
    let mut in_state = vec![PendingMemBits::default(); n_blocks];
    // Every reachable block runs once, even with an empty input. Revisit
    // it only if a predecessor contributes a new pending bit.
    let mut dirty = reachable;
    let mut changed = true;
    while changed {
        changed = false;
        for (bid, rb) in raw_blocks.iter().enumerate() {
            if !std::mem::take(&mut dirty[bid]) {
                continue;
            }
            let mut st = in_state[bid];
            let block = &mut blocks[bid];
            for (k, ins) in block.ops.iter().enumerate() {
                for &(d_lgkm0, d_vm0) in &rb.waits_before[k] {
                    st.apply_drain(d_lgkm0, d_vm0);
                }
                block.pending[k] = st;
                let cls = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
                st.apply_instr(ins, cls, kernarg_ok);
            }
            for &(d_lgkm0, d_vm0) in &rb.waits_tail {
                st.apply_drain(d_lgkm0, d_vm0);
            }
            for &succ in &block.succs {
                let prev = in_state[succ];
                let next = prev.join(&st);
                if next != prev {
                    in_state[succ] = next;
                    dirty[succ] = true;
                    changed = true;
                }
            }
        }
    }

    for b in &blocks {
        if b.ops.iter().any(is_sync) {
            return Err("unexpected sync instruction in normalized block".into());
        }
    }

    Ok(Normalized {
        blocks,
        kernarg_ok,
        waits,
        nops,
    })
}

pub(super) fn verify_block_pair(
    bid: usize,
    ob: &NormBlock,
    cb: &NormBlock,
    target: Target,
    kernarg_ok: bool,
    has_gpr_idx: bool,
) -> Result<(usize, usize, usize), String> {
    if ob.ops.len() != cb.ops.len() {
        return Err(format!(
            "block {bid} op count mismatch: {} vs {}",
            ob.ops.len(),
            cb.ops.len()
        ));
    }
    if ob.ops.last().is_some_and(is_terminator) && ob.norm_text.last() != cb.norm_text.last() {
        return Err(format!(
            "block {bid} terminator mismatch: {:?} vs {:?}",
            ob.norm_text.last(),
            cb.norm_text.last()
        ));
    }

    let mut reordered_ops = 0usize;
    let mut dep_edges_checked = 0usize;
    // Link equal occurrences in candidate order. Repeated instructions
    // must match FIFO, including duplicates on either side of a fence.
    let unchanged = ob.norm_text == cb.norm_text;
    let mut heads = HashMap::new();
    let mut next = Vec::new();
    if !unchanged {
        heads.reserve(cb.ops.len());
        next.resize(cb.ops.len(), None);
        for (pos, text) in cb.norm_text.iter().enumerate().rev() {
            next[pos] = heads.insert(text.as_str(), pos);
        }
    }
    let mut orig_to_cand = Vec::with_capacity(ob.ops.len());
    for (opos, text) in ob.norm_text.iter().enumerate() {
        let cpos = if unchanged {
            opos
        } else {
            let Some(pos) = heads.get_mut(text.as_str()) else {
                return Err(format!(
                    "block {bid} instruction mismatch at op {opos}: `{text}`"
                ));
            };
            let current = *pos;
            if let Some(n) = next[current] {
                *pos = n;
            } else {
                heads.remove(text.as_str());
            }
            current
        };
        if cpos != opos {
            if has_gpr_idx {
                return Err(format!(
                    "block {bid} reordered op `{text}` while s_set_gpr_idx is active"
                ));
            }
            reordered_ops += 1;
        }
        orig_to_cand.push(cpos);
    }

    for (opos, ins) in ob.ops.iter().enumerate() {
        let cls = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
        let cpos = orig_to_cand[opos];
        let opend = ob.pending[opos];
        let cpend = cb.pending[cpos];
        let mnem = ins.mnemonic.as_str();
        let dropped = |mask: u16| PendingMemBits::dropped(opend, cpend, mask);
        let err = |msg: &str| Err::<(usize, usize, usize), String>(msg.to_owned());
        if cls == Some(OpClass::Barrier) || is_mem_fence(ins) {
            if dropped(PendingMemBits::ALL_LGKM | PendingMemBits::ALL_VM) {
                return err("candidate crosses barrier or fence before memory drain");
            }
            continue;
        }
        if mnem.starts_with("flat_") {
            match cls {
                Some(OpClass::VmemLoad)
                    if dropped(
                        PendingMemBits::DS_WRITE
                            | PendingMemBits::DMA
                            | PendingMemBits::VMEM_STORE
                            | PendingMemBits::SMEM_STORE,
                    ) =>
                {
                    return err("candidate executes flat_load before prior write/DMA drains");
                }
                Some(OpClass::VmemStore)
                    if dropped(
                        PendingMemBits::DS_READ
                            | PendingMemBits::DS_WRITE
                            | PendingMemBits::DMA
                            | PendingMemBits::VMEM_LOAD
                            | PendingMemBits::VMEM_STORE
                            | PendingMemBits::SMEM_READ
                            | PendingMemBits::SMEM_STORE,
                    ) =>
                {
                    return err(
                        "candidate executes flat store/atomic before prior memory op drains",
                    );
                }
                _ => {}
            }
            continue;
        }
        match cls {
            Some(OpClass::DsRead) if !is_ds_meta(mnem) => {
                if dropped(PendingMemBits::DS_WRITE) {
                    return err("candidate executes ds_read before prior ds_write drains");
                }
                if dropped(PendingMemBits::DMA) {
                    return err("candidate executes ds_read before VMEM-to-LDS DMA drains");
                }
            }
            Some(OpClass::DsWrite) => {
                if dropped(PendingMemBits::DS_READ) {
                    return err("candidate overwrites LDS before prior ds_read drains");
                }
                if dropped(PendingMemBits::DMA) {
                    return err("candidate executes ds_write before VMEM-to-LDS DMA drains");
                }
            }
            Some(OpClass::VmemLdsDma) => {
                if dropped(PendingMemBits::DS_READ) {
                    return err("candidate issues VMEM-to-LDS DMA before ds_read drains");
                }
                if dropped(PendingMemBits::DS_WRITE) {
                    return err("candidate issues VMEM-to-LDS DMA before ds_write drains");
                }
                if dropped(PendingMemBits::VMEM_STORE | PendingMemBits::SMEM_STORE) {
                    return err("candidate issues VMEM-to-LDS DMA before prior store drains");
                }
            }
            Some(OpClass::VmemLoad)
                if dropped(PendingMemBits::VMEM_STORE | PendingMemBits::SMEM_STORE) =>
            {
                return err("candidate executes global load before prior store drains");
            }
            Some(OpClass::VmemStore) => {
                if dropped(PendingMemBits::VMEM_LOAD) {
                    return err("candidate executes global store before prior load drains");
                }
                if dropped(PendingMemBits::SMEM_READ) {
                    return err("candidate overwrites global memory before scalar read drains");
                }
                if dropped(PendingMemBits::DMA | PendingMemBits::SMEM_STORE) {
                    return err(
                        "candidate executes global store before DMA or scalar store drains",
                    );
                }
            }
            Some(OpClass::ScratchLoad)
                if dropped(PendingMemBits::SCRATCH_STORE | PendingMemBits::SMEM_SCRATCH_STORE) =>
            {
                return err("candidate executes scratch load before prior store drains");
            }
            Some(OpClass::ScratchStore)
                if dropped(
                    PendingMemBits::SCRATCH_LOAD
                        | PendingMemBits::SMEM_SCRATCH_READ
                        | PendingMemBits::SMEM_SCRATCH_STORE,
                ) =>
            {
                return err("candidate executes scratch store before prior load/scalar drains");
            }
            Some(OpClass::Smem)
                if mnem.starts_with("s_scratch_load_")
                    && dropped(
                        PendingMemBits::SCRATCH_STORE | PendingMemBits::SMEM_SCRATCH_STORE,
                    ) =>
            {
                return err("candidate executes scalar scratch load before store drains");
            }
            Some(OpClass::Smem)
                if mnem.starts_with("s_scratch_store_")
                    && dropped(
                        PendingMemBits::SCRATCH_LOAD
                            | PendingMemBits::SCRATCH_STORE
                            | PendingMemBits::SMEM_SCRATCH_READ
                            | PendingMemBits::SMEM_SCRATCH_STORE,
                    ) =>
            {
                return err("candidate executes scalar scratch store before prior op drains");
            }
            Some(OpClass::Smem)
                if is_smem_store(mnem)
                    && dropped(
                        PendingMemBits::VMEM_LOAD
                            | PendingMemBits::VMEM_STORE
                            | PendingMemBits::DMA
                            | PendingMemBits::SMEM_READ
                            | PendingMemBits::SMEM_STORE,
                    ) =>
            {
                return err("candidate executes scalar store before prior memory op drains");
            }
            Some(OpClass::Smem)
                if is_smem_load(mnem)
                    && !(kernarg_ok && is_kernarg_sload(ins))
                    && dropped(PendingMemBits::VMEM_STORE | PendingMemBits::SMEM_STORE) =>
            {
                return err("candidate executes scalar load before prior store drains");
            }
            _ => {}
        }
    }

    let rws: Vec<_> = ob.ops.iter().map(|ins| indep_rw(ins, target)).collect();
    let mems = indep_block_memory(&ob.ops, &rws, kernarg_ok);
    for i in 0..ob.ops.len() {
        for j in (i + 1)..ob.ops.len() {
            let mut required = rws[i].is_fence || rws[j].is_fence || rws[i].conflicts_with(&rws[j]);
            if !required {
                if let (Some(ma), Some(mb)) = (&mems[i], &mems[j]) {
                    if indep_may_alias(ma, mb) {
                        required = true;
                    }
                }
            }
            if required {
                dep_edges_checked += 1;
                if orig_to_cand[i] >= orig_to_cand[j] {
                    return Err(format!(
                        "block {bid} violates dependency edge `{}` -> `{}`",
                        ob.norm_text[i], ob.norm_text[j]
                    ));
                }
            }
        }
    }
    Ok((ob.ops.len(), dep_edges_checked, reordered_ops))
}

fn global_multiset_eq(oblocks: &[NormBlock], cblocks: &[NormBlock]) -> bool {
    let mut counts: HashMap<&str, isize> = HashMap::new();
    for b in oblocks {
        for t in &b.norm_text {
            *counts.entry(t.as_str()).or_insert(0) += 1;
        }
    }
    for b in cblocks {
        for t in &b.norm_text {
            let e = counts.entry(t.as_str()).or_insert(0);
            *e -= 1;
            if *e < 0 {
                return false;
            }
        }
    }
    counts.values().all(|&v| v == 0)
}

fn audit_side(cfg: &flow::Flow, target: Target, side: &str) -> Result<(), String> {
    // Keep diagnostic reconstruction off the successful path.
    if !verify_flow_waits_clean(cfg, target) {
        let msg = verify_flow_waits(cfg, target)
            .into_iter()
            .next()
            .map_or_else(|| "inconclusive queue analysis".to_string(), |d| d.message);
        return Err(format!("{side} wait diagnostic: {msg}"));
    }
    if !audit_flow_hazards_clean(cfg, target) {
        let msg = audit_flow_hazards(cfg, target)
            .into_iter()
            .next()
            .map_or_else(|| "inconclusive hazard analysis".to_string(), |d| d.message);
        return Err(format!("{side} hazard diagnostic: {msg}"));
    }
    Ok(())
}

struct ParsedSide {
    clauses: Result<ClauseBundles, String>,
    special_waits: Vec<String>,
    normalized: Result<Normalized, String>,
}

// Retain source label order independently of the audit CFG. Adjacent labels
// can name distinct empty blocks at the very same instruction index.
fn prepare_side(items: Vec<AsmItem>, target: Target, side: &str) -> Result<ParsedSide, String> {
    let mut labels = Vec::new();
    let mut index = 0;
    let cfg = flow::flow_from_items(items.into_iter().inspect(|item| match item {
        AsmItem::Instruction(_) => index += 1,
        AsmItem::Label { .. } => labels.push((index, item.clone())),
        AsmItem::Directive { .. } => {}
    }))?;
    audit_side(&cfg, target, side)?;
    let clauses = extract_clause_bundles(&cfg.instrs);
    let special_waits = cfg
        .instrs
        .iter()
        .filter(|ins| has_raw_or_exp_wait(ins))
        .map(|ins| strip_comment(&ins.text).to_owned())
        .collect();

    // The audit has finished. Move the instructions back out of its
    // snapshot without copying the operands, modifiers or text.
    let mut labels = labels.into_iter().peekable();
    let mut code = cfg.instrs.into_iter();
    let mut pos = 0;
    let ordered = std::iter::from_fn(|| {
        if let Some((_, label)) = labels.next_if(|(at, _)| *at == pos) {
            return Some(label);
        }
        let ins = code.next()?;
        pos += 1;
        Some(AsmItem::Instruction(flow::Instruction::unwrap_or_clone(
            ins,
        )))
    });
    let normalized = parse_normalized_cfg(ordered, target);
    Ok(ParsedSide {
        clauses,
        special_waits,
        normalized,
    })
}

fn parse_pair(
    original: &str,
    candidate: &str,
    target: Target,
) -> Result<(ParsedSide, ParsedSide), String> {
    // Report parse errors before audit errors, original before candidate,
    // regardless of the order in which the workers finish.
    let parse = |asm: &str, side| {
        parse_asm(asm)
            .map(|items| prepare_side(items, target, side))
            .map_err(|e| e.to_string())
    };
    let left = || parse(original, "original");
    let right = || parse(candidate, "candidate");
    let (a, b) = if original.len().min(candidate.len()) >= 64 * 1024
        && std::thread::available_parallelism().is_ok_and(|n| n.get() > 1)
    {
        std::thread::scope(|scope| {
            let Ok(worker) = std::thread::Builder::new().spawn_scoped(scope, right) else {
                return (left(), right());
            };
            let a = left();
            let b = worker
                .join()
                .unwrap_or_else(|_| Err("candidate audit worker failed".into()));
            (a, b)
        })
    } else {
        (left(), right())
    };
    let (a, b) = (a?, b?);
    Ok((a?, b?))
}

/// Independently verifies that `candidate_asm` preserves the CFG, non-sync instruction
/// multiset, and sound register/memory dependency order of `original_asm`, and passes both
/// wait-count and pipeline hazard audits.
pub fn verify_asm_equivalence(
    original_asm: &str,
    candidate_asm: &str,
    target: Target,
) -> Result<EquivalenceReport, String> {
    if super::leaf::applies(original_asm, target) {
        return super::equiv_leaf::verify(original_asm, candidate_asm, target);
    }
    let (orig, cand) = parse_pair(original_asm, candidate_asm, target)?;
    if orig.clauses? != cand.clauses? {
        return Err("s_clause bundle contiguity or contents changed".into());
    }
    if orig.special_waits != cand.special_waits {
        return Err("raw s_waitcnt immediate or expcnt wait sequence changed".into());
    }

    let original = orig.normalized?;
    let candidate = cand.normalized?;
    let (oblocks, cblocks) = (original.blocks, candidate.blocks);
    let (waits_before, nops_before) = (original.waits, original.nops);
    let (waits_after, nops_after) = (candidate.waits, candidate.nops);
    if oblocks.len() != cblocks.len() {
        return Err(format!(
            "basic block count mismatch: original {} vs candidate {}",
            oblocks.len(),
            cblocks.len()
        ));
    }
    let has_gpr_idx = oblocks
        .iter()
        .chain(&cblocks)
        .flat_map(|b| &b.ops)
        .any(|ins| {
            matches!(
                ins.mnemonic.as_str(),
                "s_set_gpr_idx_on" | "s_set_gpr_idx_mode"
            )
        });

    let kernarg_ok = original.kernarg_ok && candidate.kernarg_ok;

    for (bid, (ob, cb)) in oblocks.iter().zip(&cblocks).enumerate() {
        if ob.succs != cb.succs {
            return Err(format!(
                "block {bid} CFG successors mismatch: {:?} vs {:?}",
                ob.succs, cb.succs
            ));
        }
        if ob.ops.last().is_some_and(is_terminator) && ob.norm_text.last() != cb.norm_text.last() {
            return Err(format!(
                "block {bid} terminator mismatch: {:?} vs {:?}",
                ob.norm_text.last(),
                cb.norm_text.last()
            ));
        }
    }

    let mut ops_checked = 0usize;
    let mut dep_edges_checked = 0usize;
    let mut reordered_ops = 0usize;
    let mut cross_block_moves = 0usize;
    let mut first_err: Option<String> = None;
    for (bid, (ob, cb)) in oblocks.iter().zip(&cblocks).enumerate() {
        match verify_block_pair(bid, ob, cb, target, kernarg_ok, has_gpr_idx) {
            Ok((oc, dc, ro)) => {
                ops_checked += oc;
                dep_edges_checked += dc;
                reordered_ops += ro;
            }
            Err(e) => {
                first_err = Some(e);
                break;
            }
        }
    }

    if let Some(err) = first_err {
        if oblocks.len() <= 1 || !global_multiset_eq(&oblocks, &cblocks) {
            return Err(err);
        }
        let (oc, dc, ro, xm) = super::equiv_cross::verify_cross_block_blocks(
            &oblocks,
            &cblocks,
            target,
            kernarg_ok,
            has_gpr_idx,
        )?;
        ops_checked = oc;
        dep_edges_checked = dc;
        reordered_ops = ro;
        cross_block_moves = xm;
    }

    let scope = if cross_block_moves > 0 {
        "cfg+dependency-dag+cross-block+audit"
    } else {
        "cfg+dependency-dag+audit"
    };

    Ok(EquivalenceReport {
        verified: true,
        target: target.name().to_owned(),
        kernels_checked: 1,
        scope: scope.to_owned(),
        blocks_checked: oblocks.len(),
        ops_checked,
        dep_edges_checked,
        reordered_ops,
        cross_block_moves,
        waits_before,
        waits_after,
        nops_before,
        nops_after,
    })
}
