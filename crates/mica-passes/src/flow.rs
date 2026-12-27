//! Shared instruction boundaries for assembly dataflow passes.
use mica_isa::{
    encode_instruction, lookup_op, parse_asm, AsmItem, OpClass, ParsedInstruction, ParsedOperand,
};
use std::collections::HashMap;

pub(crate) struct Flow {
    pub instrs: Vec<ParsedInstruction>,
    pub preds: Vec<Vec<usize>>,
    pub succs: Vec<Vec<usize>>,
    pub reachable: Vec<bool>,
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
            let linear_from_prev = self.preds[i].len() == 1
                && self.preds[i][0] == i - 1
                && self.succs[i - 1].len() == 1
                && self.succs[i - 1][0] == i;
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
    flow_from_items(&parsed)
}

pub(crate) fn flow_from_items(items: &[AsmItem]) -> Result<Flow, String> {
    let mut instrs = Vec::new();
    let mut labels = HashMap::new();
    for item in items {
        match item {
            AsmItem::Label { name, line } => {
                if labels.insert(name.clone(), instrs.len()).is_some() {
                    return Err(format!("line {line}: duplicate label {name}"));
                }
            }
            AsmItem::Instruction(ins) => instrs.push(ins.clone()),
            _ => {}
        }
    }
    flow_from_instructions(instrs, labels)
}

pub(crate) fn flow_from_instructions(
    instrs: Vec<ParsedInstruction>,
    labels: HashMap<String, usize>,
) -> Result<Flow, String> {
    let n = instrs.len();
    let mut preds = vec![vec![]; n];
    let mut succs = vec![vec![]; n];
    for (i, ins) in instrs.iter().enumerate() {
        let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|op| op.class);
        if ins.mnemonic == "s_waitcnt" {
            encode_instruction(ins, None).map_err(|e| format!("line {}: {e}", ins.line))?;
        }
        if ins.mnemonic == "s_setpc_b64" {
            succs[i] = pc_targets(&instrs, &labels, i)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| format!("line {}: unresolved branch {}", ins.line, ins.text))?;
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
            if !succs[i].contains(&dest) {
                succs[i].push(dest);
            }
        }
        if class != Some(OpClass::Endpgm)
            && !matches!(ins.mnemonic.as_str(), "s_branch" | "s_setpc_b64")
            && i + 1 < n
            && !succs[i].contains(&(i + 1))
        {
            succs[i].push(i + 1);
        }
        for &dst in &succs[i] {
            if !preds[dst].contains(&i) {
                preds[dst].push(i);
            }
        }
    }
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
    Ok(Flow {
        instrs,
        preds,
        succs,
        reachable,
    })
}

// Resolve only straight-line PC-relative thunks and leaf calls saving PC in VCC.
fn pc_targets(
    code: &[ParsedInstruction],
    labels: &HashMap<String, usize>,
    i: usize,
) -> Option<Vec<usize>> {
    use mica_isa::asm::RegFile::S;
    use ParsedOperand::{Int, Reg};
    let set = &code[i];
    if set.text.trim() == "s_setpc_b64 vcc" {
        let start = 1 + code[..i]
            .iter()
            .rposition(|s| !s.mnemonic.starts_with("v_pk_"))?;
        if start == 0
            || code[start - 1].mnemonic != "s_branch"
            || code[start..i]
                .iter()
                .any(|s| !s.mnemonic.starts_with("v_pk_") || s.text.contains("vcc"))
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
                    || code[j - 2].text.trim() != "s_getpc_b64 vcc"
                    || code[j - 1].text.trim() != "s_add_i32 vcc_lo, vcc_lo, 8"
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

fn find_by_byte_offset(code: &[ParsedInstruction], target: u64) -> Option<usize> {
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
fn numeric(code: &[ParsedInstruction], i: usize, d: i64) -> Option<usize> {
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
