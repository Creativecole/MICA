//! Shared instruction boundaries for assembly dataflow passes.
use mica_isa::{
    encode_instruction, lookup_op, parse_asm, AsmItem, OpClass, ParsedInstruction, ParsedOperand,
};
use std::collections::HashMap;

pub(crate) struct Flow {
    pub instrs: Vec<ParsedInstruction>,
    pub preds: Vec<Vec<usize>>,
    pub reachable: Vec<bool>,
}

pub(crate) fn flow(text: &str) -> Result<Flow, String> {
    let mut instrs = Vec::new();
    let mut labels = HashMap::new();
    for item in parse_asm(text).map_err(|e| e.to_string())? {
        match item {
            AsmItem::Label { name, line } => {
                if labels.insert(name.clone(), instrs.len()).is_some() {
                    return Err(format!("line {line}: duplicate label {name}"));
                }
            }
            AsmItem::Instruction(ins) => instrs.push(ins),
            _ => {}
        }
    }
    let n = instrs.len();
    let mut preds = vec![vec![]; n];
    let mut succs = vec![vec![]; n];
    for (i, ins) in instrs.iter().enumerate() {
        let class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|op| op.class);
        if ins.mnemonic == "s_waitcnt" {
            encode_instruction(ins, None).map_err(|e| format!("line {}: {e}", ins.line))?;
        }
        if class == Some(OpClass::Branch) {
            let dest = match ins.operands.first() {
                Some(ParsedOperand::Symbol(name)) => labels.get(name).copied(),
                Some(ParsedOperand::Int(d)) => numeric(&instrs, i, *d),
                _ => None,
            }
            .filter(|&v| v < n)
            .ok_or_else(|| format!("line {}: unresolved branch {}", ins.line, ins.text))?;
            succs[i].push(dest);
        }
        if class != Some(OpClass::Endpgm) && ins.mnemonic != "s_branch" && i + 1 < n {
            succs[i].push(i + 1);
        }
        for &dst in &succs[i] {
            preds[dst].push(i);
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
        reachable,
    })
}

// SOPP displacements count dwords from the end of the branch, not instructions.
fn numeric(code: &[ParsedInstruction], i: usize, d: i64) -> Option<usize> {
    let mut delta = 4 + 4 * i64::from(i16::try_from(d).ok()?);
    if let Some(pc) = code[i].byte_offset {
        let target = pc.checked_add_signed(delta)?;
        return code.iter().position(|ins| ins.byte_offset == Some(target));
    }
    let mut j = i;
    let backwards = delta < 0;
    while delta != 0 {
        if backwards {
            j = j.checked_sub(1)?;
        }
        let len = encode_instruction(code.get(j)?, None).ok()?.len() as i64;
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
