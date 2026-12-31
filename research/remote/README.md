# Compact models • decision record • 29 December 2026

**[Start on a remote CPU host](HANDOFF.md)** · [Hash-locked environment](CPU_ENV.md) · [Streamed inference and five-scroll protocol](STREAMING.md)

**[Remote CPU readiness checklist and prize audit](AUDIT.md)** · [Independent controls](BASELINES.md)

**Start here · [Direct 3D ink pilot and five-hour plan](PARIS.md)**

The first experiment now uses raw PHercParis4 coordinates. The PHerc0139 workflow below remains the transfer study. Its registration requirements apply only to that source.

**Keep the CPU forest for December. Prepare the raw CT model for a separate experiment.** No GPU job, trained ink checkpoint or new text exists. The work below is private preparation. No data payloads were fetched for this preparation. The CPU pilot used the existing local SwitchBench cache. Nothing here authorizes a rental.

[Remote preparation and paired evaluation commands](REMOTE.md) · [Verified native render metadata](renders.json)

## What could win

The [monthly prize](https://scrollprize.org/prizes#progress-prizes) values actual use and improvement to unwrapping or ink detection. Lead with editing and a corrected mesh, with the switch replay as evidence. [Current release](https://github.com/farilyaz/PapyrusDrift/tree/ad063f57cb4d7649997dedff2341b4be4f0810c5). Claude's PHerc1218 lead remains unverified. Do not turn that lead into a positive label.

The [3D ink prize](https://scrollprize.org/prizes#3d-ink-detection-prize) closes January 10, 2027 at 11:59 pm Pacific. It evaluates readable text across scrolls. The stated expectation is at least ten consecutive letters on one or two lines in each of five regions. A large pixel count from one scroll cannot establish that. The output should be voxelwise ink evidence. A language model guessing Greek could introduce spurious letters.

## Verified inventory

[sources.json](sources.json) records the source card digest, relative label paths, mask paths, physical groups and CT locations. [native.json](native.json) lists mesh candidates, scales and bounds. Regenerate with Python 3.12, huggingface_hub 2.8.0, then run `python sources.py && python native.py` here. These read metadata only. No token was required for the directory checks.

| Source | Verified | Intended use |
|---|---|---|
| [Vesuvius Challenge 9 µm labels](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md) | 29 ink arrays, 29 supervision arrays, 3 validation masks identified via 61 Zarr metadata keys | Supervision at one plane only. Unknown locations have zero loss. |
| [Native PHerc0139](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/native9-scrollprizeorg-21slices) | Five pairs have matching shapes, 28 planes, label plane 14. IDs w035, w039, w040, w041, w044 | Transfer registration pilot. Use w035, w039 and w040 for training, w041 for validation and w044 once for testing after purging overlaps. |
| [Raw PHerc0139](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/.zarray) | Volume 20250728140407, 9.362 µm, ZYX 20974 × 6621 × 6621, uint8 in 128³ chunks | Request just the chunks needed remotely. The uncompressed full array is approximately 919 GB. |
| [Aligned labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/aligned-scrollprizeorg-21slices) | 24 entries spanning PHerc0139, PHerc0814, PHerc1667 and PHercParis4, label plane 10 of 21 per card | Second phase. Check 4× pooling, voxel centers and paired mesh for each. Hold out a complete scroll. |

All five native segments also appear among the aligned entries. Group by source segment path, never by w-number alone. The 29 sets are 24 distinct segments. Neither stacked surface renders nor annotation masks are raw input cubes.

Follow the [data terms and required attribution](https://scrollprize.org/data#licenses). Default CC BY-NC 4.0 unless overridden. Credit Angelotti et al., Vesuvius Challenge – CT Scans of Herculaneum Papyri. Preserve provenance, modifications and per-asset restrictions. Confirm release rights before including any data in an entry. The ink prize requires open release of training data, weights and code by the deadline and a coordinate ledger. No third-party weights are used here.

The four labeled objects are outside the 13 evaluation scrolls listed on December 29. Recheck before any training. The surface-based loader permits only PHerc0139 volume 20250728140407. The independent direct-point loader permits only PHercParis4 volume 20260411134726. Keep all evaluation objects out of this pilot, including PHerc1218. The highest physical z third of evaluation scrolls is reserved across reconstructions, including for pretraining, pseudo-labels and teachers subject to the official exceptions. Do not transfer the mesh model into the ink network.

## Remote preparation before renting

1. On a remote CPU host, mount only the two public sources. Use the label-plane index and matching supervision mask. Inspect values and mask conventions. Honor validation masks and exclude unknown pixels. Verify all chunks used against source metadata. Cache by object key on remote scratch storage.
2. **Registration remains the blocking test.** Each native segment has two candidate tifxyz grids, ordinary and t2, with different spacing. All five rendered shapes match their respective label arrays. For w035 both equal 28 × 5820 × 5240. Shape agreement alone is insufficient. Reproduce the upstream renderer's canvas, pixel centers, interpolation and normal sign. Compare raw resampling with the published CT profiles away from edges at 200 distributed locations per segment. Before looking at ink, require median profile correlation ≥0.95 and median absolute center shift ≤1 voxel. Exclude ambiguous grids or neighboring windings. Never infer the transform from the segment name.
3. Convert registered points and normals into raw XYZ. Use [project.py](project.py) with supervised sites and reviewed single-sheet clearance. Export raw 96³ uint8 ZYX records containing int64 bags and blank indices via numpy.savez. A bag covers three candidate voxels around a positive point. Blank negatives use only the verified center. Any conflict or unknown stays unsupervised.
4. Write JSONL with file relative to manifest, sha256, segment, volume string, origin_zyx, split and registration_checked. Record the mesh URL, label revision, chosen transform, checks, software versions and coordinates in every row. Reject overlapping split boxes. Use a separate guard band of one crop around validation and test for correlated neighbors. Keep all records remote. Record matched blank and ink counts per segment.
5. Start with 32 reviewed examples and check that the model can fit a handful. Scale only after a held-out validation improvement. At 0.844 MiB per raw crop, 2,000 examples need about 1.65 GiB before labels, cache and checkpoints. Count unique crops separately from augmentations.

## Model, controls and time budget

[InkNet](ink.py) has 143,073 parameters. The encoder uses 4, 12, 24 and 40 channels with a full-resolution detail path, three downsampling stages, trilinear skip decoder and voxel logits. Each 96³ native cube is 0.899 mm across. Per-cube normalization and inference require only the raw crop. No global coordinates, mesh or learned per-scroll setting enter inference. A smooth maximum across a thin positive slab tolerates small registration errors. Compare against center-only labels and an intensity-only baseline. Check adjacent-sheet leakage on independently verified blanks.

Use the same checkpoint and settings across scrolls. Evaluate validation average precision, precision at fixed recall, false ink on matched blank sheets, and blinded line readability on identical renders. Report by scroll and physical segment. Compare to a permitted reference only if license, provenance and crop constraints permit. A good synthetic loss, validation loss or isolated glyph is insufficient evidence of readable text.

**Budget gate.** Retain $1 of $5 for setup, storage and contingencies. The remaining $4 permits 5 hours at $0.80/hour or 10 hours at $0.40/hour before any extra charges. These are ceilings, not live quotes. Check [Runpod pricing](https://docs.runpod.io/pods/pricing) and actual offers first. Require a provider-side stop and termination plan. The trainer's time check cannot terminate a pod or guarantee a billing cap.

| Elapsed GPU time | Gate |
|---|---|
| 0–15 min | Measure examples/s, memory and data wait. Confirm gradients, crop checks and a tiny overfit. Stop on failure. |
| 15–90 min | Train center-only control and score fixed validation regions. |
| 90–240 min | Train slab loss on identical splits and step counts. Stop if predictions collapse or do not beat the control. |
| 240–300 min | Check blank-sheet leakage, fixed renders, hashes and restore. |
| Optional second 5 h | Only within budget and after transfer data are verified. Repeat on other objects, reserve one whole scroll for final evaluation. |

Use a CUDA-compatible PyTorch installation remotely. CPU tests used torch 2.16.0, numpy 2.5.5, zarr 2.18.7 and numcodecs 0.15.1. These commands run without account access.

```sh
python model.py
python ink.py
python project.py
python test_remote.py
python test_infer.py
# Only after creating reviewed records on the remote host
python train_ink.py manifest.jsonl smoke --device cpu --steps 2
python infer.py raw.zarr/0 smoke/best.pt output.zarr --um 9.362 --z 3000 3096
```

[train_ink.py](train_ink.py) uses AdamW, one crop per step and a fixed validation preview of up to 32 rows. It saves the lowest preview loss. This is a pilot trainer. Paired control training and full validation scoring are implemented and tested on synthetic examples. Real registration, real paired runs, measured throughput and an independent readability review remain outstanding. [infer.py](infer.py) uses weighted overlapping tiles, fixed weights and an exclusive upper z bound. It writes float32 results, so budget storage for a small z-range first.

## Evidence from CPU tests

- Sparse projection passed XYZ conversion, unknown masking and conflict rejection. A synthetic training step wrote and reloaded a checkpoint. Six bad manifests were rejected. Synthetic overlapping tiles had maximum absolute error 2.39 × 10⁻⁷, and a real network with random weights wrote a finite 18 × 96 × 96 Zarr slab. These are software checks only.
- [model.py](model.py) is a separate 73,058-parameter surface network using 17 CT samples, three geometric features and a validity mask. Its synthetic loss fell from 1.58 to 0.146. [pilot.py](pilot.py) used existing v0 data, 640 negative-centered and 742 positive-centered crops, five physical folds and 110 steps per fit. From the populated SwitchBench working directory run the script with its absolute path. The v0-selected 0.96 threshold found one event in calibration and **0/84 with 0 false alarms on the 85 spatially separate v1 patches**. The CT forest found 27/84 at 0.401 false alarms per 100 mm. Do not spend GPU credit on this neural configuration. Investigate full-grid negative sampling and calibration before revisiting it.
