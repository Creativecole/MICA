//! Decoded Wave64 instruction stream and per-instruction dispatch.

use std::collections::HashMap;

use mica_audit::KernelEntry;
use mica_isa::{
    decode_stream_for_target, encode_instruction_for_target, parse_asm, AsmItem, ParsedInstruction,
};

use crate::bytecode::{compute_vgpr_slots, lower_fast_op, FastOp};
use crate::mem::MemSpace;
use crate::{wave, Report};

pub(crate) struct Program {
    pub(crate) instrs: Vec<Instruction>,
    pub(crate) mnemonics: Vec<String>,
    pub(crate) vgpr_slots: usize,
}

pub(crate) struct Instruction {
    pub(crate) pc: usize,
    pub(crate) mnem_id: u16,
    pub(crate) fast: FastOp,
    pub(crate) ins: ParsedInstruction,
    pub(crate) target: Option<usize>,
}

fn fork_wave(wave: &mut wave::Wave, mask: u64, target: usize) -> bool {
    let orig_exec = wave.exec;
    let taken = orig_exec & mask;
    let fall = orig_exec & !mask;
    if taken != 0 && fall != 0 {
        // Hardware executes the path with fewer active lanes first to bound stack depth.
        wave.fork_stack.push((orig_exec, None));
        if taken.count_ones() <= fall.count_ones() {
            wave.fork_stack.push((fall, Some(wave.index + 1)));
            wave.exec = taken;
            wave.index = target;
        } else {
            wave.fork_stack.push((taken, Some(target)));
            wave.exec = fall;
            wave.index += 1;
        }
        return true;
    }
    if taken != 0 {
        wave.exec = taken;
        wave.index = target;
        return true;
    }
    wave.exec = fall;
    false
}

fn resolve_pc(
    program: &[Instruction],
    base: u64,
    addr: u64,
    op_name: &str,
) -> Result<usize, String> {
    program
        .binary_search_by_key(&addr.wrapping_sub(base), |s| s.pc as u64)
        .map_err(|_| format!("invalid {op_name} target {addr:#x}"))
}

impl Instruction {
    #[inline]
    pub(crate) fn execute(
        &self,
        (base, program): (u64, &[Instruction]),
        wave: &mut wave::Wave,
        args: &[u8],
        lds: &[Option<u32>],
        buffers: &mut MemSpace<'_>,
        report: &mut Report,
    ) -> Result<(), String> {
        wave.budget = wave
            .budget
            .checked_sub(1)
            .ok_or("wave instruction limit reached")?;
        report.op_counts[self.mnem_id as usize] += 1;
        if !matches!(self.fast, FastOp::Slow) {
            if wave.exec_fast(self.fast, &self.ins, args, lds, buffers, report)? {
                return Ok(());
            }
            wave.index += 1;
            return Ok(());
        }
        match self.ins.mnemonic.as_str() {
            "s_getpc_b64" => {
                wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
            }
            "s_setpc_b64" => {
                let addr = wave.read_sgpr64(&self.ins.operands[0])?;
                wave.index = resolve_pc(program, base, addr, "setpc")?;
                return Ok(());
            }
            "s_swappc_b64" => {
                // Read target before writing return PC so `s_swappc_b64 s[a:b], s[a:b]` works.
                let addr = wave.read_sgpr64(&self.ins.operands[1])?;
                wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
                wave.index = resolve_pc(program, base, addr, "swappc")?;
                return Ok(());
            }
            "s_call_b64" => {
                let target = self
                    .target
                    .ok_or_else(|| format!("unresolved s_call_b64 target at +{:#x}", self.pc))?;
                wave.write_sgpr64(&self.ins.operands[0], base.wrapping_add(self.pc as u64 + 4))?;
                wave.index = target;
                return Ok(());
            }
            "s_cbranch_i_fork" => {
                let target = self.target.ok_or_else(|| {
                    format!("unresolved s_cbranch_i_fork target at +{:#x}", self.pc)
                })?;
                let mask = wave.read_sgpr64(&self.ins.operands[0])?;
                if fork_wave(wave, mask, target) {
                    return Ok(());
                }
            }
            "s_cbranch_g_fork" => {
                let mask = wave.read_sgpr64(&self.ins.operands[0])?;
                if (wave.exec & mask) != 0 {
                    let addr = wave.read_sgpr64(&self.ins.operands[1])?;
                    let target = resolve_pc(program, base, addr, "s_cbranch_g_fork")?;
                    if fork_wave(wave, mask, target) {
                        return Ok(());
                    }
                } else {
                    wave.exec &= !mask;
                }
            }
            "s_cbranch_join" => {
                let saved_csp = wave.scalar(&self.ins.operands[0])?;
                if (wave.fork_stack.len() as u32) > saved_csp {
                    match wave.fork_stack.pop() {
                        Some((saved_mask, Some(resume_idx))) => {
                            wave.exec = saved_mask;
                            wave.index = resume_idx;
                            return Ok(());
                        }
                        Some((orig_exec, None)) => {
                            wave.exec = orig_exec;
                        }
                        None => {}
                    }
                }
            }
            _ if self.target.is_some() => {
                if wave.taken(&self.ins.mnemonic)? {
                    wave.index = self.target.unwrap();
                    return Ok(());
                }
            }
            _ => {
                wave.step(&self.ins, args, lds, buffers, report)?;
            }
        }
        wave.index += 1;
        Ok(())
    }
}

pub(crate) fn decode(k: &KernelEntry, target: mica_isa::Target) -> Result<Program, String> {
    let mut instrs = Vec::new();
    let mut raw_ins = Vec::new();
    let mut mnemonics = Vec::new();
    let mut mnem_map: HashMap<String, u16> = HashMap::new();
    let words = decode_stream_for_target(&k.code_bytes, target).map_err(|e| e.to_string())?;
    for word in &words {
        let mut items = parse_asm(&word.text).map_err(|e| e.to_string())?;
        let Some(AsmItem::Instruction(ins)) = items.pop() else {
            return Err(format!("invalid instruction at {:#x}", word.offset));
        };
        // Refuse encodings whose modifiers the text decoder cannot preserve.
        let mut target_index = None;
        let mut displacement = None;
        if matches!(
            ins.mnemonic.as_str(),
            "s_branch"
                | "s_cbranch_scc0"
                | "s_cbranch_scc1"
                | "s_cbranch_execz"
                | "s_cbranch_execnz"
                | "s_cbranch_vccz"
                | "s_cbranch_vccnz"
                | "s_call_b64"
                | "s_cbranch_i_fork"
                | "s_cbranch_cdbgsys"
                | "s_cbranch_cdbgsys_and_user"
                | "s_cbranch_cdbgsys_or_user"
                | "s_cbranch_cdbguser"
        ) {
            // SOPP displacements count dwords starting after the branch. A literal
            // extension word must never become an instruction entry point.
            let rel =
                i16::from_le_bytes([k.code_bytes[word.offset], k.code_bytes[word.offset + 1]]);
            let dest = (word.offset + 4)
                .checked_add_signed(isize::from(rel) * 4)
                .and_then(|pc| words.binary_search_by_key(&pc, |w| w.offset).ok())
                .ok_or_else(|| format!("invalid branch target at +{:#x}", word.offset))?;
            target_index = Some(dest);
            displacement = Some(rel);
        }
        let encoded = encode_instruction_for_target(&ins, displacement, target)
            .map_err(|e| format!("unsupported at +{:#x}: {e}", word.offset))?;
        if encoded != k.code_bytes[word.offset..word.offset + word.size] {
            return Err(format!("lossy decode at +{:#x}", word.offset));
        }
        let mnem_id = if let Some(&id) = mnem_map.get(&ins.mnemonic) {
            id
        } else {
            let id = u16::try_from(mnemonics.len()).map_err(|_| "too many distinct mnemonics")?;
            mnemonics.push(ins.mnemonic.clone());
            mnem_map.insert(ins.mnemonic.clone(), id);
            id
        };
        let fast = lower_fast_op(&ins, target_index, target);
        raw_ins.push(ins.clone());
        instrs.push(Instruction {
            pc: word.offset,
            mnem_id,
            fast,
            ins,
            target: target_index,
        });
    }
    if !instrs.iter().any(|i| i.ins.mnemonic == "s_endpgm") {
        return Err("expected final s_endpgm".into());
    }
    let vgpr_slots = compute_vgpr_slots(&raw_ins);
    Ok(Program {
        instrs,
        mnemonics,
        vgpr_slots,
    })
}
