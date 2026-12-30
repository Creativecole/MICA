# Rewriting AMDGPU code objects

Start with the `vadd.co` produced by the [README example](../README.md#example).
The optimizer writes a new file of the same length. The verifier accepts two
images, including a candidate produced outside MICA.

```sh
uv run --no-sync mica optimize vadd.co -o scheduled.co
uv run --no-sync mica verify --equivalence vadd.co scheduled.co --case vadd --seed 7
uv run --no-sync mica benchmark vadd.co scheduled.co --case vadd --timeline-json timeline.json --json
uv run --no-sync python -m tools.trace_view timeline.json -o pipeline.html
```

## Reading a result

The JSON field `verified` records acceptance of the static rewrite. Inspect
`checks` to see which additional tests ran. A missing experiment is `NOT_RUN`.

| Check | Evidence for a passing result |
| --- | --- |
| `static_equivalence` | Preserved image layout and control flow, allowed instruction motion, and clean wait and hazard checks. |
| `cpu_differential` | Both images produced identical bytes in every distinct buffer for the supplied launch. |
| `reference` | A named case also passed its numerical reference, input and guard checks. |
| `hardware` | A supported GPU benchmark executed on the requested target and checked the results before timing. |

`optimize` and `verify --equivalence` without a case run the static checks.
A successful static comparison says nothing about the algorithm computing
the intended answer. For instance, two identical kernels can both omit a store.

Use `verify_equivalence(original, candidate, case="vadd")` for a named case.
For your own launch, pass `emulate={"symbol": name, "grid": grid, "args": args}`.
The latter compares the results without a reference. MICA snapshots the
arguments once, preserves identical aliases, rejects partial overlap and
leaves caller storage untouched. Both images run with `check_async=True`.
See [replay options](emulation.md#asynchronous-replay-check_asynctrue).

## Accepted layouts

The [ELF reader](../crates/mica-audit/src/elf.rs) locates disjoint, word-aligned
kernel ranges in a linked ELF or an uncompressed Clang offload bundle.
Multi-kernel images need descriptors with matching entry addresses. Text
outside the ranges must be recognized padding, with one exception. For
gfx950 split dispatch, the reader reconstructs the loader, selector and
PC-relative jump to the second entry. Every byte of that prefix must
match, including the load drain, carry and branch displacements. These
bytes stay fixed. Only the two bodies contribute to rewrite statistics.
Relocations affecting code, additional entry points, unsupported indirect
control flow or a rejected kernel stop the entire rewrite.

Each kernel stays at its original offset. Shorter code receives trailing
`s_code_end` words. Growth fails. The verifier compares every byte outside
the kernel ranges, including host bundle members, metadata and padding.

Select one kernel for performance estimates. For example, use
`mica benchmark original.co scheduled.co --target gfx950 --symbol my_kernel --json`.
The selectors also work with `tools.trace_view --pipeline`. Omit either
selector when the remaining match is unique. An ambiguous selection fails.
Equivalence still covers every kernel in both images. Named CPU replay
requires a single kernel.

Reuse a `BinaryProfile` to compare loop counts on the same verified slice.
Each run starts with fresh wave state. The profile shares decoding, register
pressure and LDS analysis across runs.

```python
from mica import BinaryProfile

profile = BinaryProfile(image, target="gfx950", symbol="my_kernel")
metrics = profile.analyze()["metrics"]
runs = [profile.simulate(loop_iters=n) for n in (1, 2)]
```

## Choosing a pass

| Python function | Changes |
| --- | --- |
| `compact_waits` | Fold consecutive explicit wait regions in a single full-text kernel. |
| `optimize_waits` | Eliminate redundant waits, sink waits within blocks and merge adjacent waits. Also available as `optimize --waits-only`. |
| `optimize_binary` | Add threshold relaxation, scheduling, cross-block motion, hazard-slot filling and NOP reduction. |

The [full pass](../crates/mica-passes/src/rewrite.rs) first removes dead waits
and excess NOPs to expose longer scheduling regions. A dependency DAG orders
register conflicts, potential memory aliases, control transfers and fences.
Latency estimates guide the order. Register pressure limits local changes.
Raw wait immediates and waits containing `expcnt` remain fences for rewriting.

`repair_waits` is a separate, explicit operation for rejected inputs. It can
strengthen counter fields or replace an existing `s_nop 0` at a fixed offset.
With `repair_waits(image, allow_repack=True)`, a failed fixed-offset attempt
can shorten a plain integer add to make room for an M0 delay before LDS DMA
or an LGKM drain before a barrier following DS operations. For M0 delays it
can also shorten a positive scalar literal move or encode
`v_sub_u32_e64 vD, vA, sB` as `v_subrev_u32 vD, sB, vA` to preserve the
subtraction order. Both edits must fit in the same straight-line region.
An M0 subtraction before a direct LDS load keeps its original operands
and carry result. The repair inserts the same delay as for an M0 addition.

In a store loop, a repeated scalar comparison can provide a slot for the
LDS address calculation. The repair checks that both incoming paths
preserve SCC and that the bypass arms overwrite the temporary before
reading it. The loop must preserve the shift source, address and EXEC on
every backedge. Each removed shift pays for an LGKM drain between a
128-bit DS write and its barrier. Store order and branch offsets stay fixed.

Repeated LDS DMA addresses can use a signed 16-bit increment of M0.
For alternating scalar bases the repair walks all incoming paths, including
backedges. It accepts only a common base difference derived from at most
three consecutive scalar adds. The next add must overwrite SCC before any
reader can observe signed overflow in place of unsigned carry.

An early MFMA read on a branch target can use a delay before the branch.
In a masked tail, a plain `v_sub_i32` with a scalar first source can become
`v_sub_u32` to make room for a delay before the read. Both forms subtract
modulo 2³² without changing VCC. The reassembled kernel must pass the
pipeline audit on every path.

If the block lacks space for every M0 delay, the scheduler tries independent
register operations within 128 instructions of each gap. It keeps memory
order and stops at control flow, synchronization and EXEC writes. The verifier
compares the result with the same block in its original order, padded with
explicit delays and the strengthened waits. Branch offsets, kernel size and
non-code bytes stay fixed.

For an MFMA result read too early by `v_pk_fma_f32`, the scheduler moves
adjacent packed consumers together. It checks the target's wait states
after each move and keeps the first safe position. A conflicting register
access, fence or control-flow boundary stops the search. The reference
uses explicit NOPs for the missing states on the original paths.

The repaired image must pass a fresh decode and wait and hazard checks.
Only that image can serve as the baseline for a subsequent rewrite.
Repair makes no equivalence claim about the original.

For gfx950 kernels that save the return PC in VCC, the rewriter accepts
one shared leaf of packed multiplies. Every caller must save the PC,
add eight to its low word and branch into the leaf. Repacking keeps
all call sites, branch destinations and the return at their byte offsets.
The audit assumes the low-word addition does not wrap at load time.

The repair strengthens waits before barriers and checks every instruction
pair that changes order against XML operand directions. It preserves memory
issue order. A dead carry can fund a shorter M0 increment. At a VCC branch,
three or five independent LDS reads can fill the corresponding delay after
the comparison, freeing one word for a drain before it. The subsequent
optimizer can replace an explicit VM/LGKM wait with a one-state NOP only
when the next instruction still drains both queues.

## Independent equivalence verifier

[The verifier](../crates/mica-passes/src/rewrite/equiv.rs) reconstructs the CFG,
including blocks containing only synchronization. It matches repeated
instructions in occurrence order and checks dependency edges. It obtains
operand directions from AMD ISA tables and uses its own register and alias
analysis. Pending memory operations flow across branches and loop backedges.

For an ordinary block the non-synchronization instruction multiset must
match. [Cross-block checks](../crates/mica-passes/src/rewrite/equiv_cross.rs)
handle three additional cases.

- Contiguous fallthrough blocks can form one scheduling region when each
  internal edge is the sole way in and out.
- A loop-header operation can move to a unique preheader when its inputs
  are invariant, its destination has one definition and the relevant lane
  mask is stable.
- A pure operation can sink into a single-predecessor branch arm if the
  other arm cannot read its result. Each hop is checked independently.

A masked vector write preserves inactive lanes. If an arm changes `EXEC`,
writes lane 0 and restores the mask, lanes 1 through 63 can still read the
old value. The scheduler tracks this with backward dataflow. The verifier
follows the moved definition forward through the sibling paths. Both
restrict such motion to explicitly reviewed full-width operations.

`cross_block_ops_moved` counts transformations across all passes and kernels.
`cross_block_moves` in the verification report counts net changes of block
membership. An operation can move more than once.

## CPU measurements

Run both evaluations against the [pinned AITER cache](emulation.md).
The first command requires launch inputs and references. The second checks
every cached file, including images the optimizer must reject.

```sh
uv run --no-sync python -m tools.optimize_waits_eval --binary --seed 7 --aiter-cache target/aiter -o target/replay.json
uv run --no-sync python -m tools.bench_rewrite --repeat 3 --analyze-repairs --aiter-cache target/aiter -o target/rewrite.json
```

The reports record Git revision and working-tree state, the native module
digest, AITER revision and a portable command. At AITER revision `04fea636`,
the seed-7 replay suite covers 20 native launches and 31 AITER launches
on 27 distinct AITER images. Read `summary.aiter.static` for edits per unique
input and `summary.aiter.dynamic` for instruction counts across all launches.
The two renormalization settings of a top-k kernel count as two launches.

The full-cache check returns 1 if any image is rejected and writes the
reasons to `results`. The pinned CPU run accepted 37 of 80 originals,
including the BF16 and FP16 split-dispatch reducers. Of the other 43,
seven passed after fixed-offset repairs and 36 after repacking. The latter
include both MLA v4 images with 70 calls each. Their 190 pipeline hazard
findings per image clear after repair. These are static checks. The CPU
replay test exercises both paths of a smaller packed leaf, and neither
full MLA image has been validated on a GPU.

`--analyze-barriers` limits the analysis to fixed-offset repairs on inputs
with barrier diagnostics. Neither option writes a modified binary.

The cache-gated regressions replay MHC Seam v4s, two FMHA dQ conversions
and two FMoE SiLU kernels against CPU references before and after scheduling
the repaired images. The FMoE case covers one expert with 32 tokens and
eight extra input rows for prefetch. It does not establish bounds for a
tightly allocated input or cover other routing patterns.

The four block-scaled FP8 GEMMs replay one 32×128 or 48×128 output tile
at K = 768 and 1536, with one K split. The CPU reference applies the
block scales to the unshuffled inputs, adds bias and keeps the upper
16 bits of each FP32 result, matching the packed BF16 epilogue. The
test uses signed unit inputs and checks the output guard and input buffers.

The BF16 Split-K tests compare a 32×64 FP32 output tile at K = 768 with
the unshuffled CPU product for one and two splits on both targets. The
two-split `clean` variant uses serial grid order so the first workgroup can
publish its semaphore. This run does not test concurrent forward progress.

`optimize_ms` and `verify_ms` are median host processing times. Use
`--filter` to time a subset.

## Timing limits

`simulate_perf` models one issue per wave per clock. Independent pipes can
issue together. The clock includes the final issue. Every clock counts once
as busy or stalled, and the stall reasons partition the stalled clocks.
The scoreboard models VM and LGKM fields in combined and immediate waits.
It has no separate export queue. Pipe occupancy can overlap across pipes.

Use a positive `loop_iters`. Check `completed` before comparing cycles.
The simulator stops when a wave needs more than 200,000 instructions
(`stop_reason="step_limit"`) or the scheduler cannot advance
(`"no_progress"`). `steps_per_wave` reports issued instructions for each wave.
Benchmarking and tuning reject partial runs. For deeply nested loops,
try `mica benchmark original.co scheduled.co --loop-iters 2`.
A timeline's `truncated` flag
only describes the event buffer. Check `summary.completed` separately.

The model is uncalibrated. `mica benchmark --gpu --case ...` requires ROCm
and a matching GPU. With `--aiter-case`, MICA replays the matching pinned
image on CPU and reports only device readiness for `--gpu`. Follow the
[MI300X guide](roofline-guide.md) for hardware timing and counters.
