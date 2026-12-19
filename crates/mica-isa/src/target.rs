//! Hardware architecture specifications and residency (occupancy) equations for
//! AMD CDNA 3 (`gfx942`, Instinct MI300X) and CDNA 4 (`gfx950`, Instinct MI350X/MI355X).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Supported AMD CDNA GPU architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Target {
    /// CDNA 3 architecture (AMD Instinct MI300X / MI325X, `EF_AMDGPU_MACH = 0x4C`).
    Gfx942,
    /// CDNA 4 architecture (AMD Instinct MI350X / MI355X, `EF_AMDGPU_MACH = 0x4F`).
    Gfx950,
}

impl Target {
    /// Parses a target architecture name such as `"gfx942"` or `"gfx950"`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gfx942" | "cdna3" | "mi300x" => Ok(Self::Gfx942),
            "gfx950" | "cdna4" | "mi350x" | "mi355x" => Ok(Self::Gfx950),
            other => Err(format!(
                "unsupported target '{other}': expected 'gfx942' or 'gfx950'"
            )),
        }
    }

    /// Resolves a target from the low 8 bits (`EF_AMDGPU_MACH`) of ELF `e_flags`.
    pub fn from_elf_mach(mach: u32) -> Result<Self, String> {
        match mach & 0xFF {
            0x4C => Ok(Self::Gfx942),
            0x4F => Ok(Self::Gfx950),
            other => Err(format!(
                "unsupported ELF EF_AMDGPU_MACH {other:#04x}: expected 0x4c (gfx942) or 0x4f (gfx950)"
            )),
        }
    }

    /// Canonical LLVM/ROCm target name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gfx942 => "gfx942",
            Self::Gfx950 => "gfx950",
        }
    }

    /// Full AMDHSA target triple string for `.amdgcn_target`.
    pub const fn triple(self) -> &'static str {
        match self {
            Self::Gfx942 => "amdgcn-amd-amdhsa--gfx942",
            Self::Gfx950 => "amdgcn-amd-amdhsa--gfx950",
        }
    }

    /// ELF `e_flags` value (`EF_AMDGPU_MACH` | `EF_AMDGPU_GENERIC_VERSION_V` code object v5).
    pub const fn elf_flags(self) -> u32 {
        match self {
            Self::Gfx942 => 0x0000_054C,
            Self::Gfx950 => 0x0000_054F,
        }
    }

    /// Hardware specification table for this target.
    pub const fn spec(self) -> TargetSpec {
        match self {
            Self::Gfx942 => TargetSpec {
                name: "gfx942",
                wave_size: 64,
                compute_units: 304,
                simds_per_cu: 4,
                max_waves_per_simd: 8,
                unified_vgpr_per_simd: 512,
                max_vgprs_per_wave: 256,
                max_agprs_per_wave: 256,
                max_sgprs_per_wave: 102,
                vgpr_granule: 8,
                accum_granule: 4,
                sgpr_granule: 16,
                lds_bytes_per_cu: 64 * 1024,
                lds_banks: 32,
                max_wg_size: 1024,
                max_vmcnt: 63,
                max_lgkmcnt: 15,
                max_expcnt: 7,
                datasheet_bf16_tflops: 1307.44,
                datasheet_hbm_gbs: 5300.0,
                supports_f8f6f4: false,
                supports_ds_transpose: false,
            },
            Self::Gfx950 => TargetSpec {
                name: "gfx950",
                wave_size: 64,
                compute_units: 256,
                simds_per_cu: 4,
                max_waves_per_simd: 8,
                unified_vgpr_per_simd: 512,
                max_vgprs_per_wave: 256,
                max_agprs_per_wave: 256,
                max_sgprs_per_wave: 102,
                vgpr_granule: 8,
                accum_granule: 4,
                sgpr_granule: 16,
                lds_bytes_per_cu: 160 * 1024,
                lds_banks: 64,
                max_wg_size: 1024,
                max_vmcnt: 63,
                max_lgkmcnt: 15,
                max_expcnt: 7,
                datasheet_bf16_tflops: 2500.0,
                datasheet_hbm_gbs: 8000.0,
                supports_f8f6f4: true,
                supports_ds_transpose: true,
            },
        }
    }

    /// Computes workgroup residency (occupancy) per CU and chip-wide for a resource footprint.
    ///
    /// CDNA 3 and CDNA 4 share a unified 512-dword per-SIMD register file between
    /// architected VGPRs and AGPRs (`accum_offset` rounded to 4, total rounded to 8).
    pub fn residency(
        self,
        vgprs: u32,
        agprs: u32,
        lds_bytes: u32,
        wgsize: u32,
    ) -> Result<Residency, String> {
        self.residency_with_sgprs(vgprs, agprs, lds_bytes, wgsize, 0)
    }

    /// Include reserved SGPRs in the per-wave footprint. Zero omits this constraint.
    pub fn residency_with_sgprs(
        self,
        vgprs: u32,
        agprs: u32,
        lds_bytes: u32,
        wgsize: u32,
        sgprs: u32,
    ) -> Result<Residency, String> {
        let s = self.spec();
        if sgprs > 112 {
            return Err(format!(
                "SGPR footprint {sgprs} exceeds 112 including reservations"
            ));
        }

        if wgsize == 0 || wgsize > s.max_wg_size {
            return Err(format!(
                "workgroup size {wgsize} out of bounds [1, {}]",
                s.max_wg_size
            ));
        }
        if vgprs > s.max_vgprs_per_wave {
            return Err(format!(
                "VGPR count {vgprs} exceeds {} limit {}",
                s.name, s.max_vgprs_per_wave
            ));
        }
        if agprs > s.max_agprs_per_wave {
            return Err(format!(
                "AGPR count {agprs} exceeds {} limit {}",
                s.name, s.max_agprs_per_wave
            ));
        }
        if lds_bytes > s.lds_bytes_per_cu {
            return Err(format!(
                "LDS size {lds_bytes} B exceeds {} CU limit {} B",
                s.name, s.lds_bytes_per_cu
            ));
        }

        let waves_per_wg = wgsize.div_ceil(s.wave_size);
        let max_waves_cu = s.simds_per_cu * s.max_waves_per_simd;

        // Hardware allocation granules: accum_offset aligned to 4, total unified VGPRs aligned to 8.
        let alloc_vgprs = round_up(vgprs.max(1), s.accum_granule);
        let alloc_total = if agprs > 0 {
            round_up(alloc_vgprs + agprs, s.vgpr_granule)
        } else {
            round_up(vgprs.max(1), s.vgpr_granule)
        };
        if alloc_total > s.unified_vgpr_per_simd {
            return Err(format!(
                "unified VGPR+AGPR allocation {alloc_total} exceeds {} SIMD file {}",
                s.name, s.unified_vgpr_per_simd
            ));
        }

        let waves_by_reg = (s.unified_vgpr_per_simd / alloc_total).min(s.max_waves_per_simd);
        // LLVM 22 AMDGPUBaseInfo.cpp, getTotalNumSGPRs and getSGPRAllocGranule.
        // The descriptor encodes groups of eight, allocation uses sixteen.
        let waves_by_sgpr =
            (800 / round_up(sgprs.max(1), s.sgpr_granule)).min(s.max_waves_per_simd);
        let wgs_by_sgpr = waves_by_sgpr * s.simds_per_cu / waves_per_wg;
        let wgs_by_waves = max_waves_cu / waves_per_wg;
        let wgs_by_reg = (waves_by_reg * s.simds_per_cu) / waves_per_wg;
        let wgs_by_lds = if lds_bytes == 0 {
            wgs_by_waves
        } else {
            // LDS allocated in 512-byte blocks per workgroup on gfx9.
            let alloc_lds = round_up(lds_bytes, 512);
            s.lds_bytes_per_cu / alloc_lds
        };

        let wgs_per_cu = wgs_by_waves
            .min(wgs_by_reg)
            .min(wgs_by_lds)
            .min(wgs_by_sgpr);
        if wgs_per_cu == 0 {
            return Err(format!(
                "kernel cannot fit even 1 workgroup per CU (waves_per_wg={waves_per_wg}, \
                 unified_reg={alloc_total}, lds={lds_bytes})"
            ));
        }

        let limiter =
            if wgs_per_cu == wgs_by_reg && wgs_by_reg < wgs_by_waves && wgs_by_reg <= wgs_by_lds {
                "vgpr+agpr"
            } else if wgs_per_cu == wgs_by_sgpr && wgs_by_sgpr < wgs_by_waves {
                "sgpr"
            } else if wgs_per_cu == wgs_by_lds && wgs_by_lds < wgs_by_waves {
                "lds"
            } else {
                "wave_slots"
            };

        let active_waves_per_cu = wgs_per_cu * waves_per_wg;
        let occupancy_pct = (active_waves_per_cu as f64 / max_waves_cu as f64) * 100.0;

        Ok(Residency {
            target: self,
            waves_per_wg,
            allocated_unified_vgprs: alloc_total,
            wgs_per_cu,
            wgs_per_chip: wgs_per_cu * s.compute_units,
            active_waves_per_cu,
            occupancy_pct,
            limiter: limiter.to_owned(),
        })
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Static hardware parameters for a CDNA target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetSpec {
    /// Canonical architecture name.
    pub name: &'static str,
    /// Lanes per wavefront (64 on CDNA).
    pub wave_size: u32,
    /// Compute Units per full-chip partition.
    pub compute_units: u32,
    /// SIMD execution units per CU.
    pub simds_per_cu: u32,
    /// Maximum resident wavefronts per SIMD.
    pub max_waves_per_simd: u32,
    /// Unified VGPR + AGPR register file dwords per SIMD.
    pub unified_vgpr_per_simd: u32,
    /// Maximum architected VGPRs addressable per wave.
    pub max_vgprs_per_wave: u32,
    /// Maximum architected AGPRs addressable per wave.
    pub max_agprs_per_wave: u32,
    /// Maximum architected user SGPRs per wave (excluding VCC/FLAT_SCRATCH/XNACK).
    pub max_sgprs_per_wave: u32,
    /// Total VGPR+AGPR allocation granularity.
    pub vgpr_granule: u32,
    /// `accum_offset` granularity separating VGPRs and AGPRs.
    pub accum_granule: u32,
    /// SGPR allocation granularity.
    pub sgpr_granule: u32,
    /// Local Data Share (LDS) bytes per CU.
    pub lds_bytes_per_cu: u32,
    /// Number of 32-bit LDS memory banks.
    pub lds_banks: u32,
    /// Maximum work-items per workgroup.
    pub max_wg_size: u32,
    /// Maximum `vmcnt` field value.
    pub max_vmcnt: u8,
    /// Maximum `lgkmcnt` field value.
    pub max_lgkmcnt: u8,
    /// Maximum `expcnt` field value.
    pub max_expcnt: u8,
    /// Datasheet BF16 dense matrix peak TFLOP/s (reference only; real roofline is TDP-bound).
    pub datasheet_bf16_tflops: f64,
    /// Datasheet HBM bandwidth in GB/s.
    pub datasheet_hbm_gbs: f64,
    /// Whether CDNA 4 `f8f6f4` / MX-scaled MFMA instructions are supported.
    pub supports_f8f6f4: bool,
    /// Whether CDNA 4 `ds_read_*_tr_*` transpose LDS loads are supported.
    pub supports_ds_transpose: bool,
}

/// Computed occupancy and workgroup residency summary for a kernel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Residency {
    /// Target architecture.
    pub target: Target,
    /// Wavefronts per workgroup.
    pub waves_per_wg: u32,
    /// Allocated unified VGPR + AGPR count per wave (after hardware rounding).
    pub allocated_unified_vgprs: u32,
    /// Concurrent resident workgroups per CU.
    pub wgs_per_cu: u32,
    /// Concurrent resident workgroups across the entire chip.
    pub wgs_per_chip: u32,
    /// Active concurrent wavefronts per CU.
    pub active_waves_per_cu: u32,
    /// Percentage of maximum wave slots occupied per CU.
    pub occupancy_pct: f64,
    /// Primary occupancy bottleneck (`"vgpr+agpr"`, `"sgpr"`, `"lds"`, or `"wave_slots"`).
    pub limiter: String,
}

const fn round_up(val: u32, align: u32) -> u32 {
    if align == 0 {
        val
    } else {
        val.div_ceil(align) * align
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gfx942_residency_unified_register_file() {
        // 128 VGPR + 128 AGPR = 256 unified => 2 waves/SIMD => 8 waves/CU => 2 WGs of 256 threads.
        let r = Target::Gfx942.residency(128, 128, 32 * 1024, 256).unwrap();
        assert_eq!(r.allocated_unified_vgprs, 256);
        assert_eq!(r.wgs_per_cu, 2);
        assert_eq!(r.active_waves_per_cu, 8);
        assert_eq!(r.limiter, "vgpr+agpr");
    }

    #[test]
    fn sgpr_allocation_limits_waves() {
        for target in [Target::Gfx942, Target::Gfx950] {
            let r = target.residency_with_sgprs(8, 0, 0, 256, 104).unwrap();
            assert_eq!((r.wgs_per_cu, r.limiter.as_str()), (7, "sgpr"));
        }
    }

    #[test]
    fn gfx950_allows_160kb_lds() {
        assert!(Target::Gfx942.residency(64, 64, 128 * 1024, 256).is_err());
        let r = Target::Gfx950.residency(64, 64, 128 * 1024, 256).unwrap();
        assert_eq!(r.wgs_per_cu, 1);
        assert_eq!(r.limiter, "lds");
    }
}
