# A bounded path to five-scroll evaluation

**Current decision.** Do not rent hardware yet. Use the [remote CPU checklist](HANDOFF.md) first. Only the reference implementation and the streamed, batch-one, float32 weighted blend are candidates for the first real score comparison. All measurements below are synthetic tests or calculations from metadata. The architecture exists. There is no frozen trained ink model, measured production throughput, identified line of text or prize result.

## What must remain fixed

The [official 3D rules](https://scrollprize.org/prizes#3d-ink-detection-prize) require a crop-local model and unchanged settings across evaluation objects. A 96³ input covers 0.829–0.899 mm on the primary scans, below 2.5 mm. Normalization, convolutions, GroupNorm and upsampling operate independently within each crop. Batch elements do not communicate. Tiling uses only geometric position for weighted averaging. A mesh can be used to evaluate completed output separately. It must never guide crop selection, normalization, masking, scoring or post-processing of inference. All 13 objects and alternate reconstructions remain excluded from training at every stage.

The published instructions support simple blending. The weighted reference is the clearest match. A hard core is a fixed zero/one weighting. Treat it as experimental pending verification. Cropping away a halo cannot guarantee equivalence here because both input normalization and GroupNorm depend on the entire 96³ field. Smaller tiles or a larger shared feature map would change this model. Reducing precision after blending is a storage decision that still requires a reader-compatible decoder and readability checks. The official acceptance of any specific output encoding has not been established. Retain float32 probabilities for judging.

## Implementation and measured differences

[Reference](infer.py) keeps the existing 72-step global anchors, floor-clipped Hann weights and normalized overlap. Each tile updates the output. [Stream](stream.py) processes XY blocks and keeps a rolling set of at most three 72-plane buffers. It flushes each output chunk once after every contributor has arrived. It never reads the output. The tradeoff is repeated inference on tiles crossing an XY block boundary. Changing block size or batching does not move the global anchors. Inspect the executed tile count, not just unique tiles.

| Variant | Maximum absolute difference | Interpretation |
|---|---:|---|
| Weighted float32, batch 1 | 0 | Exact agreement in both synthetic comparison cases |
| Weighted float32, batch 2 | 0 on random-weight InkNet | Other processes and devices can round differently. A separate simple batch-3 test differed by 2.98 × 10⁻⁷. |
| Weighted float16 output | 0.00024415 | Half the logical storage. Round only the final probabilities. |
| Weighted uint8 output | 0.001961 | Quarter storage. Divide by 255 when reading. Small ink contrasts can disappear. |
| Core, 72-step anchors | 0.12004 | Nominal 12-voxel halo on each interior side, split at overlap midpoint |
| Sparse, 96-step anchors | 0.30803 | No regular halo. Last anchor moves inward for coverage. Faster candidate with visible risk of seams. |

[Reproduce](test_stream.py) with a fixed seed. Values are rounded and specific to invented inputs and random weights. The 96×96×183 network input includes one all-zero tile. A separate 247×136×144 irregular output crossed XY and Z boundaries with 96 tile evaluations, 16 unique writes, 5,122,656 peak accumulator bytes and bitwise agreement. Recheck the real checkpoint on a fixed small region with both infer.py and stream.py, compare maximum absolute error and seam slices, and preserve any deviation. Bitwise agreement is not promised across devices.

## Arithmetic and storage

The [plan generator](five.py) sums Conv3d output elements times input channels times kernel volume. The forward-hook test counts **2,425,171,968 MACs per tile**, about 4.85 GFLOP if a multiply and add count separately. This excludes normalization, activation, interpolation, sigmoid, data movement, decompression and blending. A batch still does the same arithmetic per tile. The simple reference's tile-output updates involve reads and writes. The stream replaces those updates with buffered writes and may spend more MACs.

| Five scans | Unique / executed tiles | Forward calls | Nominal TMAC | Source GiB, perfect reuse / none | Output GiB, logical / padded |
|---|---:|---:|---:|---:|---:|
| 256³ probes, weighted f32, block 288, batch 1 | 550 / 550 | 550 | 1.334 | 0.594 / 4.984 | 0.3125 / 0.352 |
| Probes, weighted f16, block 512, batch 2 | 550 / 550 | 284 | 1.334 | 0.594 / 4.984 | 0.156 / 0.176 |
| Probes, core u8, block 288 | 440 / 440 | 440 | 1.067 | 0.453 / 3.828 | 0.078 / 0.088 |
| Probes, sparse u8, block 288 | 260 / 260 | 260 | 0.631 | 0.490 / 1.641 | 0.078 / 0.088 |
| 512×512×4096 strips, weighted f32, block 288 | 20,938 / 30,096 | 30,096 | 72.988 | 11.488 / 287.889 | 20 / 26.697 |
| Strips, weighted f16, block 512, batch 2 | 20,938 / 24,412 | 12,240 | 59.203 | 11.488 / 229.791 | 10 / 11.25 |

The five scans' entire approximate upper thirds have 7,791,429 distinct reference tiles and 10,656 GiB of logical f32 output. All 13 have 16,422,821 tiles and 22,484 GiB. Streaming limits live workspace. It cannot make that sweep economical. Never extrapolate speed from the number of parameters.

The 13 primary array descriptors were verified as 128³ uncompressed uint8 chunks. Read bounds count a full chunk per cache miss, excluding metadata, filesystem prefetch, retries and protocol overhead. The stream defaults to a 128 MiB LRU. Its 288-block float32 accumulator bound is 68.34 MiB, reduced to 54 MiB for the probes. The planner reserves additional cache, encoding and codec capacity, 192 MiB per batch element and 512 MiB base overhead. Its 944 MiB probe RAM allowance is a heuristic. Use an OS memory limit and measure peak RSS separately. No GPU memory or rate is inferred. At a hypothetical 2 end-to-end tiles/s, the probes take 275 seconds and the default strips 4.18 hours, excluding startup. Remeasure on the actual host. A five-hour training rental should not also be assigned the strip sweep.

## Panel and readability protocol

[Fixed probe plan](five-probe.json) uses the first three 9.362 µm and first two 8.64 µm objects in the metadata list. PHerc0125, PHerc0191, PHerc0211, PHerc0268 and PHerc0800. Each center is determined solely by shape at fractions 5/6, 7/10 and 1/2 in ZYX. These are geometric probes in the high-z third. They may contain voids, damaged papyrus or no ink. Record those outcomes. The longer strip enlarges the same window to a nominal X span of 35.4–38.3 mm. A straight X span need not follow a written line. It cannot guarantee ten letters.

1. Freeze all inputs and one checkpoint using validation only. Pass transfer and the checkpoint gate. Record the exact code revision, dependencies, validation selection, decoder and settings. Do not change them after inspecting an evaluation object.
2. Plan first. Use a trusted read-only mount with the original public object tree. The runner matches .zarray digests, checks the contributing chunk keys before executing each region and refuses missing inputs. Explicitly investigate sparse fill behavior. Never infer a blank sheet from missing data. Keep both the raw store and output directories on remote storage.
3. On each probe record source occupancy, nonconstant CT fraction, elapsed time, requested and completed tiles, peak RSS, bytes and output range. Count every predeclared object. Skip expansion for constant inputs, absent paper, corrupt results, unexplained reference mismatch or infeasible throughput. Such probes are indeterminate for readability. If coverage is inadequate, predeclare a new uniform regional grid before another inference run, log the enlarged budget and retain failures.
4. Only after inference, independently render the saved probability field around the recto with the same physical slab, orientation and contrast for all comparisons. Compare to a strong public reference only with appropriate provenance. Keep neighboring sheet controls. Randomize method order and hide identities for independent review. Record crop IDs, coverage gaps, panel hashes, visible consecutive letters, legibility confidence, disagreements and bleed. Never infer missing letters from context. For an unrenderable section record the reason. No mesh may be an input to ink inference.
5. The official expectation is at least ten consecutive letters over one or two lines in each of at least five evaluation regions. Experts judge the total text. Fixed probes and point AP do not certify this threshold. If strips fail to cover connected writing, report insufficient coverage and supply the reproducible z-range script for organizer evaluation. A submission still requires real weights, training-coordinate disclosure, code, method description, inference instructions and compliant public releases by the deadline. This private preparation does not create those permissions.

## Commands

Run from submission/remote in the locked environment. The following commands are metadata-only. No checkpoint is read by the planning commands.

```sh
python five.py --table
python five.py --stage probe --tiles-per-sec 2
python panel_runner.py /mnt/ct "$CHECKPOINT" /scratch/probe
python panel_runner.py /mnt/ct "$CHECKPOINT" /scratch/strip --stage strip
```

Only after remote checks, on approved Linux CPU capacity, supply the checkpoint hash returned by checkpoint_gate.py. The runner defaults to at most 600 tile executions, 6 GiB of pessimistic reads and 0.5 GiB of padded outputs for the complete panel. It refuses the strip by default. Do not increase limits automatically.

```sh
python panel_runner.py /mnt/ct "$CHECKPOINT" /scratch/probe --checkpoint-sha256 "$EXPECTED" --execute
python five.py --stage probe --verify /scratch/probe --checkpoint "$CHECKPOINT"
```

Verification checks completeness, chunk presence, matching settings, coordinates and checkpoint identity. It does not measure legibility or guarantee authentic payloads. Preserve the five source metadata digests and locally computed chunk hashes with results. An interrupted stream has complete=false. Use a fresh output directory for a rerun. Only training data preparation supports resume.

For general z-range use the primary level-0 array directory. Omitting X and Y covers full planes. Both bounds are zero-based, with exclusive upper bounds. First run reference planning and streamed planning. The original reference uses --plan for planning and writes by default. The streamed path writes only with --execute. The example is a bounded PHerc0125 probe.

```sh
python infer.py "$ARRAY" "$CHECKPOINT" /scratch/reference --z 17238 17494 --y 5742 5998 --x 4065 4321 --um 9.362 --plan
python stream.py "$ARRAY" "$CHECKPOINT" /scratch/stream --z 17238 17494 --y 5742 5998 --x 4065 4321 --um 9.362
```
