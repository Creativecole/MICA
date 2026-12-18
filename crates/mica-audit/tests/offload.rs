//! Offload archive contract and malformed-input tests.
use mica_audit::unbundle_offload;
use mica_isa::Target::{Gfx942, Gfx950};

const SIGNATURE: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";

fn archive(entries: &[(&str, &[u8])], padding: usize) -> Vec<u8> {
    let mut bytes = SIGNATURE.to_vec();
    bytes.extend((entries.len() as u64).to_le_bytes());
    let start = bytes.len() + entries.iter().map(|(id, _)| 24 + id.len()).sum::<usize>() + padding;
    let mut payload = Vec::new();
    for (id, data) in entries {
        for value in [start + payload.len(), data.len(), id.len()] {
            bytes.extend((value as u64).to_le_bytes());
        }
        bytes.extend(id.as_bytes());
        payload.extend_from_slice(data);
    }
    bytes.resize(start, 0);
    bytes.extend(payload);
    bytes
}

const A: &str = "hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-";
const B: &str = "hip-amdgcn-amd-amdhsa--gfx950";

#[test]
fn handles_raw_compressed_and_absent_targets() {
    let missing = unbundle_offload(&archive(&[(B, b"other")], 0), Gfx942).unwrap_err();
    assert!(missing.0.contains(B));
    assert_eq!(unbundle_offload(b"\x7fELF", Gfx942).unwrap(), b"\x7fELF");
    assert!(unbundle_offload(b"CCOB", Gfx950)
        .unwrap_err()
        .0
        .contains("CCOB"));
    for input in [archive(&[], 0), archive(&[(B, b"other")], 7)] {
        assert!(unbundle_offload(&input, Gfx942)
            .unwrap_err()
            .0
            .contains("gfx942"));
    }
}

#[test]
fn rejects_a_lookalike_id_but_accepts_a_triple_with_environment() {
    let entries: &[(&str, &[u8])] = &[
        ("other-gfx942", b"wrong"),
        ("hipv4-amdgcn-amd-amdhsa-unknown-gfx942:xnack+", b"right"),
    ];
    assert_eq!(
        unbundle_offload(&archive(entries, 16), Gfx942).unwrap(),
        b"right"
    );
}

#[test]
fn lookup_matches_exact_architecture_and_keeps_first_variant() {
    let entries: &[(&str, &[u8])] = &[
        ("host-x86_64-unknown-linux-gnu", b""),
        ("hipv4-amdgcn-amd-amdhsa--gfx9420", b"wrong"),
        (A, b"first"),
        (B, b"second"),
        ("hip-amdgcn-amd-amdhsa--gfx942", b"duplicate"),
    ];
    for padding in [0, 1, 3, 16, 4096] {
        let image = archive(entries, padding);
        assert_eq!(unbundle_offload(&image, Gfx942).unwrap(), b"first");
        assert_eq!(unbundle_offload(&image, Gfx950).unwrap(), b"second");
    }
}

#[test]
fn roundtrip_many_offsets_and_sizes() {
    for n in 0..128 {
        let a = vec![0xaa; n];
        let b = vec![0xbb; 127 - n];
        let input = archive(&[(A, &a), (B, &b)], n % 17);
        assert_eq!(unbundle_offload(&input, Gfx942).unwrap(), a);
        assert_eq!(unbundle_offload(&input, Gfx950).unwrap(), b);
    }
}

#[test]
fn truncated_directory_or_payload_is_an_error() {
    let full = archive(&[(A, b"data"), (B, b"payload")], 0);
    for n in SIGNATURE.len()..full.len() {
        assert!(unbundle_offload(&full[..n], Gfx950).is_err(), "prefix {n}");
    }
}

#[test]
fn untrusted_lengths_never_panic() {
    for n in [u64::MAX, u64::MAX - 1, 1 << 63] {
        for field in [24, 32, 40, 48] {
            let mut bytes = archive(&[(A, b"test")], 0);
            bytes[field..field + 8].copy_from_slice(&n.to_le_bytes());
            assert!(unbundle_offload(&bytes, Gfx942).is_err(), "at {field}");
        }
    }
}

#[test]
fn refuses_directory_as_code_and_checks_later_entries() {
    let mut bytes = archive(&[(A, b"test")], 0);
    bytes[32..40].fill(0);
    assert!(unbundle_offload(&bytes, Gfx942).is_err());
    let mut bytes = archive(&[(A, b"test"), (B, b"bad")], 0);
    bytes.pop();
    assert!(unbundle_offload(&bytes, Gfx942).is_err());
}
