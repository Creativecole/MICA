//! Local release-mode microbenchmark for the public owned extraction API.
//! Run with cargo test --release -p mica-audit --test timing -- --ignored --nocapture

use mica_audit::unbundle_offload;
use mica_isa::Target;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "wall-clock timings are machine-dependent"]
fn extraction_median() {
    for (n, len) in [(4, 256), (32, 4096), (2, 1048576)] {
        let ids: Vec<String> = (0..n)
            .map(|i| {
                format!(
                    "hipv4-amdgcn-amd-amdhsa--{}",
                    if i + 1 == n { "gfx942" } else { "gfx950" }
                )
            })
            .collect();
        let mut buf = b"__CLANG_OFFLOAD_BUNDLE__".to_vec();
        buf.extend((n as u64).to_le_bytes());
        let mut start = 32 + n * (24 + ids[0].len());
        for id in ids {
            for v in [start, len, id.len()] {
                buf.extend((v as u64).to_le_bytes());
            }
            buf.extend(id.as_bytes());
            start += len;
        }
        buf.resize(start, 5);
        let count = if len > 4096 { 400 } else { 30000 };
        let mut times = Vec::new();
        for _ in 0..7 {
            let now = Instant::now();
            for _ in 0..count {
                black_box(unbundle_offload(black_box(&buf), Target::Gfx942).unwrap());
            }
            times.push(now.elapsed().as_nanos() / count);
        }
        times.sort();
        println!("{n} x {len} median {} ns", times[3]);
    }
}
