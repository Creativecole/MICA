//! Target-specific CDNA 3 (`gfx942`) and CDNA 4 (`gfx950`) issue-pipe and latency profiles.

use mica_isa::{OpClass, Target};

/// Execution pipe modeled by the binary DAG scheduler and static stall-cycle proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecPipe {
    /// Vector ALU pipe (regular FP32/INT32/FP16/BF16 ops).
    Valu,
    /// Transcendental / special-function pipe (`v_exp`, `v_log`, `v_rcp`, `v_rsq`, `v_sqrt`, trig).
    Trans,
    /// Scalar ALU pipe.
    Salu,
    /// Matrix FMA pipe.
    Mfma,
    /// Vector memory (global/buffer/scratch/DMA) pipe.
    Vmem,
    /// Local data share (DS) pipe.
    Lds,
    /// Scalar memory pipe.
    Smem,
    /// Branch / barrier / terminator pipe.
    Branch,
    /// Waits, NOPs, clock reads, and unclassified instructions.
    Misc,
}

impl ExecPipe {
    /// Total number of modeled execution pipes.
    pub const PIPE_COUNT: usize = 9;

    /// Dense array index in `0..Self::PIPE_COUNT`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Valu => 0,
            Self::Trans => 1,
            Self::Salu => 2,
            Self::Mfma => 3,
            Self::Vmem => 4,
            Self::Lds => 5,
            Self::Smem => 6,
            Self::Branch => 7,
            Self::Misc => 8,
        }
    }
}

/// Issue-pipe occupancy and nominal result latency (in shader clocks) for one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpProfile {
    /// Execution pipe consumed by the instruction.
    pub pipe: ExecPipe,
    /// Cycles before the same execution pipe accepts another wave issue.
    pub issue_cycles: u32,
    /// Nominal cycles from issue until dependent consumers avoid stalling.
    pub result_latency: u32,
}

fn is_transcendental(mnemonic: &str) -> bool {
    mnemonic.starts_with("v_exp_")
        || mnemonic.starts_with("v_log_")
        || mnemonic.starts_with("v_rcp_")
        || mnemonic.starts_with("v_rsq_")
        || mnemonic.starts_with("v_sqrt_")
        || mnemonic.starts_with("v_sin_")
        || mnemonic.starts_with("v_cos_")
}

/// Returns the target-specific execution pipe, issue cost, and result latency for an instruction.
pub fn op_profile(target: Target, class: Option<OpClass>, mnemonic: &str) -> OpProfile {
    match class {
        Some(OpClass::Mfma) => {
            let (issue, lat) = if mnemonic.contains("32x32") {
                match target {
                    // CDNA 4 keeps 32x32 MFMA at 32-cycle pipe occupancy (higher K per op).
                    Target::Gfx950 => (32, 32),
                    Target::Gfx942 => (32, 32),
                }
            } else if mnemonic.contains("16x16x4_f64") {
                match target {
                    Target::Gfx950 => (16, 16),
                    Target::Gfx942 => (32, 32),
                }
            } else if mnemonic.contains("16x16") {
                (16, 16)
            } else if mnemonic.contains("4x4") {
                (8, 8)
            } else {
                (16, 16)
            };
            OpProfile {
                pipe: ExecPipe::Mfma,
                issue_cycles: issue,
                result_latency: lat,
            }
        }
        Some(OpClass::VmemLoad | OpClass::VmemLdsDma | OpClass::ScratchLoad) => OpProfile {
            pipe: ExecPipe::Vmem,
            issue_cycles: 4,
            result_latency: 120,
        },
        Some(OpClass::VmemStore | OpClass::ScratchStore) => OpProfile {
            pipe: ExecPipe::Vmem,
            issue_cycles: 4,
            result_latency: 4,
        },
        Some(OpClass::DsRead) => {
            let lat = if mnemonic.starts_with("ds_read2") || mnemonic.contains("b128") {
                24
            } else {
                20
            };
            OpProfile {
                pipe: ExecPipe::Lds,
                issue_cycles: 4,
                result_latency: lat,
            }
        }
        Some(OpClass::DsWrite) => OpProfile {
            pipe: ExecPipe::Lds,
            issue_cycles: 4,
            result_latency: 4,
        },
        Some(OpClass::Smem) => OpProfile {
            pipe: ExecPipe::Smem,
            issue_cycles: 4,
            result_latency: 40,
        },
        Some(OpClass::Valu) => {
            if is_transcendental(mnemonic) {
                OpProfile {
                    pipe: ExecPipe::Trans,
                    issue_cycles: 16,
                    result_latency: 16,
                }
            } else if mnemonic.starts_with("v_accvgpr_") {
                OpProfile {
                    pipe: ExecPipe::Valu,
                    issue_cycles: 4,
                    result_latency: 8,
                }
            } else {
                OpProfile {
                    pipe: ExecPipe::Valu,
                    issue_cycles: 4,
                    result_latency: 4,
                }
            }
        }
        Some(OpClass::Salu) => OpProfile {
            pipe: ExecPipe::Salu,
            issue_cycles: 4,
            result_latency: 4,
        },
        Some(OpClass::Branch | OpClass::Barrier | OpClass::Endpgm) => OpProfile {
            pipe: ExecPipe::Branch,
            issue_cycles: 4,
            result_latency: 4,
        },
        Some(OpClass::Nop | OpClass::Wait | OpClass::Clock) | None => OpProfile {
            pipe: ExecPipe::Misc,
            issue_cycles: 4,
            result_latency: 4,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differentiates_cdna3_and_cdna4_profiles() {
        let p_942_f64 = op_profile(
            Target::Gfx942,
            Some(OpClass::Mfma),
            "v_mfma_f64_16x16x4_f64",
        );
        let p_950_f64 = op_profile(
            Target::Gfx950,
            Some(OpClass::Mfma),
            "v_mfma_f64_16x16x4_f64",
        );
        assert_eq!(p_942_f64.issue_cycles, 32);
        assert_eq!(p_950_f64.issue_cycles, 16);

        let p_mxfp4 = op_profile(
            Target::Gfx950,
            Some(OpClass::Mfma),
            "v_mfma_scale_f32_16x16x128_f8f6f4",
        );
        assert_eq!(p_mxfp4.pipe, ExecPipe::Mfma);
        assert_eq!(p_mxfp4.issue_cycles, 16);
        assert_eq!(p_mxfp4.result_latency, 16);

        let p_32 = op_profile(
            Target::Gfx942,
            Some(OpClass::Mfma),
            "v_mfma_f32_32x32x8_bf16",
        );
        assert_eq!(p_32.issue_cycles, 32);

        let p_exp = op_profile(Target::Gfx942, Some(OpClass::Valu), "v_exp_f32");
        assert_eq!(p_exp.pipe, ExecPipe::Trans);
        assert_eq!(p_exp.issue_cycles, 16);
        assert_eq!(p_exp.result_latency, 16);

        let p_ds = op_profile(Target::Gfx942, Some(OpClass::DsRead), "ds_read_b64");
        let p_ds2 = op_profile(Target::Gfx942, Some(OpClass::DsRead), "ds_read2_b64");
        let p_ds128 = op_profile(Target::Gfx942, Some(OpClass::DsRead), "ds_read_b128");
        assert_eq!(p_ds.result_latency, 20);
        assert_eq!(p_ds2.result_latency, 24);
        assert_eq!(p_ds128.result_latency, 24);

        let p_vm = op_profile(
            Target::Gfx942,
            Some(OpClass::VmemLoad),
            "buffer_load_dwordx4",
        );
        assert_eq!(p_vm.pipe, ExecPipe::Vmem);
        assert_eq!(p_vm.result_latency, 120);

        let p_sm = op_profile(Target::Gfx942, Some(OpClass::Smem), "s_load_dwordx2");
        assert_eq!(p_sm.pipe, ExecPipe::Smem);
        assert_eq!(p_sm.result_latency, 40);
    }
}
