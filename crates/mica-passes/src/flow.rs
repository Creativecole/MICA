//! Shared instruction boundaries for assembly dataflow passes.
use mica_isa::{
    encode_instruction, lookup_op, parse_asm, AsmItem, OpClass, ParsedInstruction, ParsedOperand,
};
use std::collections::HashMap;

// Rewrite snapshots share immutable instructions. Only a replacement
// wait or NOP needs fresh operands and text.
pub(crate) type Instruction = std::sync::Arc<ParsedInstruction>;

pub(crate) struct Flow {
    pub instrs: Vec<Instruction>,
    pub preds: Edges,
    pub succs: Edges,
    pub reachable: Vec<bool>,
}

// Most instructions have one successor and one predecessor. Keep adjacent
// lists in one buffer per direction instead of allocating per instruction.
pub(crate) struct Edges {
    offsets: Vec<usize>,
    targets: Vec<usize>,
}

impl std::ops::Index<usize> for Edges {
    type Output = [usize];

    fn index(&self, i: usize) -> &[usize] {
        &self.targets[self.offsets[i]..self.offsets[i + 1]]
    }
}

impl Edges {
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &[usize]> + ExactSizeIterator {
        self.offsets.windows(2).map(|w| &self.targets[w[0]..w[1]])
    }

    fn reversed(&self) -> Self {
        let mut offsets = vec![0; self.offsets.len()];
        for &dst in &self.targets {
            offsets[dst + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        // Fill in source order to preserve predecessor traversal at joins.
        let mut next = offsets.clone();
        let mut targets = vec![0; self.targets.len()];
        for (src, edges) in self.iter().enumerate() {
            for &dst in edges {
                targets[next[dst]] = src;
                next[dst] += 1;
            }
        }
        Self { offsets, targets }
    }
}

/// Maximal straight-line basic block inside a `Flow` (`start..end` with linear interior edges).
#[derive(Clone, Debug)]
pub(crate) struct BasicBlock {
    pub start: usize,
    pub end: usize,
    pub preds: Vec<usize>,
    pub succs: Vec<usize>,
    pub reachable: bool,
}

/// Compressed basic-block CFG and reverse-postorder traversal derived from a `Flow`.
pub(crate) struct BlockCfg {
    pub blocks: Vec<BasicBlock>,
    pub rpo: Vec<usize>,
}

impl Flow {
    /// Compresses instruction-level `Flow` edges into basic blocks and computes RPO order.
    pub(crate) fn block_cfg(&self) -> BlockCfg {
        let n = self.instrs.len();
        if n == 0 {
            return BlockCfg {
                blocks: Vec::new(),
                rpo: Vec::new(),
            };
        }

        let mut starts = Vec::with_capacity((n / 8).max(4));
        starts.push(0usize);
        for i in 1..n {
            let linear_from_prev = self.preds[i] == [i - 1] && self.succs[i - 1] == [i];
            if !linear_from_prev {
                starts.push(i);
            }
        }

        let nb = starts.len();
        let mut instr_to_block = vec![0usize; n];
        let mut blocks = Vec::with_capacity(nb);
        for (bid, &start) in starts.iter().enumerate() {
            let end = starts.get(bid + 1).copied().unwrap_or(n);
            for slot in &mut instr_to_block[start..end] {
                *slot = bid;
            }
            blocks.push(BasicBlock {
                start,
                end,
                preds: Vec::new(),
                succs: Vec::new(),
                reachable: self.reachable[start],
            });
        }

        for block in &mut blocks {
            let start = block.start;
            let last = block.end - 1;
            let mut bpreds = Vec::with_capacity(self.preds[start].len());
            for &p in &self.preds[start] {
                if self.reachable[p] {
                    let pb = instr_to_block[p];
                    if !bpreds.contains(&pb) {
                        bpreds.push(pb);
                    }
                }
            }
            let mut bsuccs = Vec::with_capacity(self.succs[last].len());
            for &s in &self.succs[last] {
                if self.reachable[s] {
                    let sb = instr_to_block[s];
                    if !bsuccs.contains(&sb) {
                        bsuccs.push(sb);
                    }
                }
            }
            block.preds = bpreds;
            block.succs = bsuccs;
        }

        // Iterative DFS from entry block 0 to compute reverse postorder (RPO).
        let mut visited = vec![false; nb];
        let mut postorder = Vec::with_capacity(nb);
        if blocks[0].reachable {
            let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
            visited[0] = true;
            while let Some((b, next_idx)) = stack.last_mut() {
                let bid = *b;
                if *next_idx < blocks[bid].succs.len() {
                    let succ = blocks[bid].succs[*next_idx];
                    *next_idx += 1;
                    if !visited[succ] {
                        visited[succ] = true;
                        stack.push((succ, 0));
                    }
                } else {
                    postorder.push(bid);
                    stack.pop();
                }
            }
        }
        postorder.reverse();

        BlockCfg {
            blocks,
            rpo: postorder,
        }
    }
}

pub(crate) fn flow(text: &str) -> Result<Flow, String> {
    let parsed = parse_asm(text).map_err(|e| e.to_string())?;
    flow_from_items(parsed)
}

/// Packed multiplies neither enqueue memory operations nor retire them.
/// Check the leaf with all incoming queues, but propagate each caller's
/// own queue to its continuation. This shortcut is invalid for latency
/// analysis, which needs the actual instructions between call and return.
pub(crate) fn wait_flow(text: &str) -> Result<Flow, String> {
    let cfg = flow(text)?;
    if !cfg.instrs.iter().any(|ins| vcc_pc(ins, "s_setpc_b64")) {
        return Ok(cfg);
    }
    let mut resume = vec![false; cfg.instrs.len()];
    let mut stop = vec![false; cfg.instrs.len()];
    for (i, ins) in cfg.instrs.iter().enumerate() {
        if !vcc_pc(ins, "s_setpc_b64") {
            continue;
        }
        let start = packed_leaf_start(&cfg.instrs, i);
        if cfg.instrs[start..i]
            .iter()
            .all(|op| op.mnemonic == "v_pk_mul_f32")
        {
            stop[i] = true;
            for &next in &cfg.succs[i] {
                resume[next - 1] = true;
            }
        }
    }
    if !stop.contains(&true) {
        return Ok(cfg);
    }
    let mut targets = Vec::with_capacity(cfg.succs.targets.len());
    let mut offsets = Vec::with_capacity(cfg.succs.offsets.len());
    offsets.push(0);
    for (i, edges) in cfg.succs.iter().enumerate() {
        if !stop[i] {
            targets.extend_from_slice(edges);
        }
        if resume[i] {
            targets.push(i + 1);
        }
        offsets.push(targets.len());
    }
    Ok(connect(cfg.instrs, Edges { offsets, targets }))
}

pub(crate) fn flow_from_items(items: impl IntoIterator<Item = AsmItem>) -> Result<Flow, String> {
    let items = items.into_iter();
    let mut instrs = Vec::with_capacity(items.size_hint().0);
    let mut labels = HashMap::new();
    for item in items {
        match item {
            AsmItem::Label { name, line } => {
                if labels.insert(name.clone(), instrs.len()).is_some() {
                    return Err(format!("line {line}: duplicate label {name}"));
                }
            }
            AsmItem::Instruction(ins) => instrs.push(Instruction::new(ins)),
            _ => {}
        }
    }
    flow_from_instructions(instrs, labels)
}

pub(crate) fn flow_from_instructions(
    instrs: Vec<Instruction>,
    labels: HashMap<String, usize>,
) -> Result<Flow, String> {
    let n = instrs.len();
    let mut offsets = Vec::with_capacity(n + 1);
    let mut targets = Vec::with_capacity(n);
    let mut returns = Vec::new();
    offsets.push(0);
    for (i, ins) in instrs.iter().enumerate() {
        // Only scalar instructions can change the program counter.
        let class = if ins.mnemonic.starts_with("s_") {
            lookup_op(&ins.mnemonic, false).map(|op| op.class)
        } else {
            None
        };
        if ins.mnemonic == "s_waitcnt" {
            encode_instruction(ins, None).map_err(|e| format!("line {}: {e}", ins.line))?;
        }
        if ins.mnemonic == "s_setpc_b64" {
            if vcc_pc(ins, "s_setpc_b64") {
                returns.push(i);
            }
            let destinations = pc_targets(&instrs, &labels, i)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| format!("line {}: unresolved branch {}", ins.line, ins.text))?;
            targets.extend(destinations);
        } else if ins.mnemonic == "s_swappc_b64" {
            return Err(format!(
                "line {}: unresolved indirect call {}",
                ins.line, ins.text
            ));
        } else if class == Some(OpClass::Branch) {
            let target_op = if matches!(ins.mnemonic.as_str(), "s_call_b64" | "s_cbranch_i_fork") {
                ins.operands.get(1)
            } else {
                ins.operands.first()
            };
            let dest = match target_op {
                Some(ParsedOperand::Symbol(name)) => labels.get(name).copied(),
                Some(ParsedOperand::Int(d)) => numeric(&instrs, i, *d),
                _ => None,
            }
            .filter(|&v| v < n)
            .ok_or_else(|| format!("line {}: unresolved branch {}", ins.line, ins.text))?;
            targets.push(dest);
        }
        if class != Some(OpClass::Endpgm)
            && !matches!(ins.mnemonic.as_str(), "s_branch" | "s_setpc_b64")
            && i + 1 < n
            && !targets[offsets[i]..].contains(&(i + 1))
        {
            targets.push(i + 1);
        }
        offsets.push(targets.len());
    }
    let cfg = connect(instrs, Edges { offsets, targets });
    // Symbol checks alone miss numeric branches and resolved PC thunks
    // entering the leaf or bypassing part of the saved-PC sequence.
    for ret in returns {
        let start = packed_leaf_start(&cfg.instrs, ret);
        for dst in start..=ret {
            for &src in &cfg.preds[dst] {
                if dst > start && src + 1 == dst {
                    continue;
                }
                if src < 2
                    || cfg.succs[ret].binary_search(&(src + 1)).is_err()
                    || cfg.preds[src] != [src - 1]
                    || cfg.preds[src - 1] != [src - 2]
                {
                    return Err(format!(
                        "line {}: unresolved leaf entry",
                        cfg.instrs[src].line
                    ));
                }
            }
        }
    }
    Ok(cfg)
}

fn connect(instrs: Vec<Instruction>, succs: Edges) -> Flow {
    let n = instrs.len();
    let preds = succs.reversed();
    let mut reachable = vec![false; n];
    let mut work = Vec::new();
    if n > 0 {
        work.push(0);
    }
    while let Some(i) = work.pop() {
        if !reachable[i] {
            reachable[i] = true;
            work.extend(succs[i].iter().copied());
        }
    }
    Flow {
        instrs,
        preds,
        succs,
        reachable,
    }
}

fn unmodified(ins: &ParsedInstruction) -> bool {
    ins.mods.is_empty() && ins.op_abs | ins.op_neg | ins.op_sext == 0
}

pub(crate) fn vcc_pc(ins: &ParsedInstruction, mnemonic: &str) -> bool {
    ins.mnemonic == mnemonic
        && unmodified(ins)
        && matches!(ins.operands.as_slice(), [ParsedOperand::Named(dst)] if dst == "vcc")
}

fn adds_return_offset(ins: &ParsedInstruction) -> bool {
    use ParsedOperand::{Int, Named};
    ins.mnemonic == "s_add_i32"
        && unmodified(ins)
        && matches!(ins.operands.as_slice(), [Named(dst), Named(src), Int(8)]
            if dst == "vcc_lo" && src == "vcc_lo")
}

fn packed_leaf_start(code: &[Instruction], end: usize) -> usize {
    let mut start = end;
    while start > 0 && code[start - 1].mnemonic.starts_with("v_pk_") {
        start -= 1;
    }
    start
}

// Resolve only straight-line PC-relative thunks and leaf calls saving PC in VCC.
fn pc_targets(
    code: &[Instruction],
    labels: &HashMap<String, usize>,
    i: usize,
) -> Option<Vec<usize>> {
    use mica_isa::asm::RegFile::S;
    use ParsedOperand::{Int, Reg};
    let set = &code[i];
    if vcc_pc(set, "s_setpc_b64") {
        let start = packed_leaf_start(code, i);
        if start == 0
            || code[start - 1].mnemonic != "s_branch"
            || code[start..i].iter().any(|s| {
                !s.mnemonic.starts_with("v_pk_")
                    || s.operands
                        .iter()
                        .any(|op| matches!(op, ParsedOperand::Named(name) if name.contains("vcc")))
            })
        {
            return None;
        }
        let mut returns = vec![];
        for (j, s) in code.iter().enumerate() {
            if matches!(s.operands.first(),Some(ParsedOperand::Symbol(name)) if labels.get(name).is_some_and(|l|(start..=i).contains(l)))
            {
                if j < 2
                    || j + 1 >= code.len()
                    || s.mnemonic != "s_branch"
                    || !vcc_pc(&code[j - 2], "s_getpc_b64")
                    || !adds_return_offset(&code[j - 1])
                    || labels.values().any(|&l| l == j || l == j - 1)
                {
                    return None;
                }
                returns.push(j + 1);
            }
        }
        return Some(returns);
    }
    let [Reg {
        file: S,
        start,
        count: 2,
    }] = set.operands.as_slice()
    else {
        return None;
    };
    let lo = Reg {
        file: S,
        start: *start,
        count: 1,
    };
    let hi = Reg {
        file: S,
        start: start.checked_add(1)?,
        count: 1,
    };
    let [get, add, carry] = code.get(i.checked_sub(3)?..i)? else {
        return None;
    };
    let [d, a, Int(offset)] = add.operands.as_slice() else {
        return None;
    };
    if get.mnemonic != "s_getpc_b64"
        || get.operands != set.operands
        || add.mnemonic != "s_add_u32"
        || d != &lo
        || a != &lo
        || carry.mnemonic != "s_addc_u32"
        || carry.operands != [hi.clone(), hi, Int(0)]
        || labels.values().any(|&l| l > i - 3 && l <= i)
    {
        return None;
    }
    let target = get
        .byte_offset?
        .checked_add(4)?
        .checked_add_signed(*offset)?;
    Some(vec![find_by_byte_offset(code, target)?])
}

fn find_by_byte_offset(code: &[Instruction], target: u64) -> Option<usize> {
    // Disassembled code has strictly increasing byte offsets; binary search when possible.
    if code.first().and_then(|i| i.byte_offset).is_some()
        && code.last().and_then(|i| i.byte_offset).is_some()
    {
        if let Ok(idx) = code.binary_search_by_key(&Some(target), |ins| ins.byte_offset) {
            return Some(idx);
        }
    }
    code.iter().position(|ins| ins.byte_offset == Some(target))
}

// SOPP displacements count dwords from the end of the branch, not instructions.
fn numeric(code: &[Instruction], i: usize, d: i64) -> Option<usize> {
    let mut delta = 4 + 4 * i64::from(i16::try_from(d).ok()?);
    if let Some(pc) = code[i].byte_offset {
        let target = pc.checked_add_signed(delta)?;
        return find_by_byte_offset(code, target);
    }
    let mut j = i;
    let backwards = delta < 0;
    while delta != 0 {
        if backwards {
            j = j.checked_sub(1)?;
        }
        let len = encode_instruction(code.get(j)?, Some(0)).ok()?.len() as i64;
        if backwards {
            delta += len;
        } else {
            delta -= len;
            j += 1;
        }
        if delta != 0 && (delta < 0) != backwards {
            return None;
        }
    }
    Some(j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_edges_preserve_order_at_joins_loops_and_dead_blocks() {
        let f = flow(
            "s_cbranch_scc1 next\nnext:\ns_cbranch_scc0 exit\ns_branch next\n\
             s_branch exit\nexit:\ns_endpgm",
        )
        .unwrap();
        assert_eq!(f.succs[0], [1]);
        assert_eq!(f.succs[1], [4, 2]);
        assert_eq!(f.preds[1], [0, 2]);
        assert_eq!(f.preds[4], [1, 3]);
        assert_eq!(f.reachable, [true, true, true, false, true]);
        assert!(f.succs[4].is_empty());
        assert!(f.preds[0].is_empty());
        for (src, dests) in f.succs.iter().enumerate() {
            for (dst, sources) in f.preds.iter().enumerate() {
                assert_eq!(dests.contains(&dst), sources.contains(&src));
            }
        }
        let empty = flow("").unwrap();
        assert_eq!(empty.preds.iter().count(), 0);
        assert_eq!(empty.succs.iter().count(), 0);
    }
}
