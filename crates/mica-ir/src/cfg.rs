//! Immutable control-flow graph (`Snapshot`) built from a [`Program`].

use std::collections::{HashMap, VecDeque};
use std::fmt;

use mica_isa::{lookup_op, OpClass};

use crate::instr::Program;
use crate::value::Operand;

/// Control-flow construction refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfgError {
    /// Human-readable cause.
    pub message: String,
}

impl fmt::Display for CfgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CfgError {}

/// Immutable, pre-analyzed view of a [`Program`] and its instruction-level CFG.
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// Underlying immutable program.
    pub program: Program,
    /// Mapping from label name to instruction index.
    pub labels: HashMap<String, usize>,
    /// Outgoing control-flow edges per instruction index.
    pub succs: Vec<Vec<usize>>,
    /// Incoming control-flow edges per instruction index.
    pub preds: Vec<Vec<usize>>,
    /// Reachability flags starting from instruction 0.
    pub reachable: Vec<bool>,
}

impl Snapshot {
    /// Validates labels and branches and constructs an immutable [`Snapshot`].
    pub fn build(program: Program) -> Result<Self, CfgError> {
        let n = program.instrs.len();
        let mut labels = HashMap::new();
        for (i, ins) in program.instrs.iter().enumerate() {
            if let Some(lbl) = &ins.label {
                if labels.insert(lbl.clone(), i).is_some() {
                    return Err(CfgError {
                        message: format!("duplicate label '{lbl}'"),
                    });
                }
            }
        }

        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];

        for (i, ins) in program.instrs.iter().enumerate() {
            if ins.is_label() || ins.wait_directive.is_some() {
                if i + 1 < n {
                    add_edge(&mut succs, &mut preds, i, i + 1);
                }
                continue;
            }
            let op_class = lookup_op(&ins.mnemonic, ins.has_lds_mod()).map(|o| o.class);
            match op_class {
                Some(OpClass::Endpgm) => {}
                Some(OpClass::Branch) => {
                    let target_lbl = ins.srcs.iter().chain(&ins.dsts).find_map(|o| match o {
                        Operand::Label(l) => Some(l.as_str()),
                        _ => None,
                    });
                    if let Some(lbl) = target_lbl {
                        let &dst = labels.get(lbl).ok_or_else(|| CfgError {
                            message: format!(
                                "instruction {i} (`{}`) branches to undefined label '{lbl}'",
                                ins.mnemonic
                            ),
                        })?;
                        add_edge(&mut succs, &mut preds, i, dst);
                    } else {
                        return Err(CfgError {
                            message: format!("instruction {i} needs a branch label before padding"),
                        });
                    }
                    // Conditional branches also fall through to the next instruction.
                    if !ins.mnemonic.trim().eq_ignore_ascii_case("s_branch") && i + 1 < n {
                        add_edge(&mut succs, &mut preds, i, i + 1);
                    }
                }
                _ => {
                    if i + 1 < n {
                        add_edge(&mut succs, &mut preds, i, i + 1);
                    }
                }
            }
        }

        let mut reachable = vec![false; n];
        if n > 0 {
            let mut q = VecDeque::new();
            reachable[0] = true;
            q.push_back(0usize);
            while let Some(u) = q.pop_front() {
                for &v in &succs[u] {
                    if !reachable[v] {
                        reachable[v] = true;
                        q.push_back(v);
                    }
                }
            }
        }

        Ok(Self {
            program,
            labels,
            succs,
            preds,
            reachable,
        })
    }

    /// Number of rows in the instruction stream.
    pub fn len(&self) -> usize {
        self.program.instrs.len()
    }

    /// Returns true if the instruction stream is empty.
    pub fn is_empty(&self) -> bool {
        self.program.instrs.is_empty()
    }
}

fn add_edge(succs: &mut [Vec<usize>], preds: &mut [Vec<usize>], u: usize, v: usize) {
    if !succs[u].contains(&v) {
        succs[u].push(v);
    }
    if !preds[v].contains(&u) {
        preds[v].push(u);
    }
}
