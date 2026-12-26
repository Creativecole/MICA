//! Independent translation validation for CDNA register allocation and canonical IR digests.
//!
//! This crate intentionally does NOT depend on `mica-passes`. It builds its own control-flow
//! graph, backward liveness fixpoint, interference checker, and forward in-flight asynchronous
//! load tracker directly from `mica-ir` and `mica-isa`.

mod bitset;
pub mod regalloc;

use mica_ir::Program;
use sha2::{Digest, Sha256};

pub use regalloc::{
    validate_regalloc, validate_regalloc_json, RegAllocClaim, RegAllocValidationReport,
    RegAllocViolation,
};

/// Computes the lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Computes the canonical SHA-256 hex digest of a serialized IR [`Program`].
pub fn program_digest(program: &Program) -> String {
    let bytes = serde_json::to_vec(program).unwrap_or_default();
    sha256_hex(&bytes)
}

/// Parses a JSON-serialized [`Program`] and returns its canonical SHA-256 hex digest.
pub fn program_sha256_hex_json(program_json: &str) -> Result<String, String> {
    let program: Program =
        serde_json::from_str(program_json).map_err(|e| format!("invalid Program JSON: {e}"))?;
    Ok(program_digest(&program))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mica_isa::Target;

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn program_digest_is_deterministic_and_json_roundtrips() {
        let prog = Program {
            name: "digest_test".into(),
            target: Target::Gfx942,
            wgsize: 64,
            lds_bytes: 0,
            args: vec![],
            values: vec![],
            instrs: vec![],
            user_sgpr_count: 2,
            workgroup_ids: [true, false, false],
        };
        let d1 = program_digest(&prog);
        let json = serde_json::to_string(&prog).unwrap();
        let d2 = program_sha256_hex_json(&json).unwrap();
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 64);
    }
}
