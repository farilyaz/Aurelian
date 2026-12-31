# First training experiment • direct PHercParis4 ink labels

[Read the independent audit and remote checklist first](AUDIT.md)

**Decision for December 29.** Start with [direct 3D point annotations](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/README.md). They remove a major uncertainty for the pilot because each ink or blank label already has a raw voxel coordinate. Use the PHerc0139 surface registration work for an independent transfer study. Keep everything here private until we have evidence worth releasing.

The [January 10 3D prize](https://scrollprize.org/prizes#3d-ink-detection-prize) rewards readable text on multiple evaluation scrolls. The first deliverable is evidence of a repeatable ink signal from small raw cubes. Position on a sparse point benchmark alone cannot establish decipherment. PHercParis4 is outside the 13 listed evaluation objects as checked on December 29. No prior search outputs or models enter this training path.

## Source and permissions

- The [official model card](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra) reports 2,929 ink and 6,698 no-ink points. Many belong to the same scribbles, so 9,627 is an upper bound on individual locations before exclusions. The model saw all of them. Do not use its weights or predictions for this holdout comparison.
- The public bucket lists a 1,359,340-byte VC3D file. The [official parser at c9ca2dc](https://github.com/ScrollPrize/villa/blob/c9ca2dc52a7a47ba0df2bfef377639e4b96f16a1/vesuvius/src/vesuvius/ink_detection/paris4_3d_gambiarra/labels.py) supplies its SHA-256 and coordinate convention. The remote loader verifies the bytes, counts and declared source before reading CT. Use the annotation folder's [MIT notice](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/LICENSE) when redistributing. Original scans and derivatives retain [Vesuvius data terms and attribution](https://scrollprize.org/data#licenses), ordinarily CC BY-NC 4.0.
- Verified [raw level 1 metadata](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/1/.zarray) for volume 20260411134726. The shape in ZYX is 37892 × 16347 × 16347, with uncompressed 128³ uint8 chunks. Level 0 XYZ points become level 1 ZYX by reversing the axes, subtracting 0.5 and dividing by two. Conflicting labels at the same rounded voxel are dropped. Unlabeled voxels never enter the loss.
- A further [PHerc1667 source](https://huggingface.co/buckets/scrollprize/datasets/resolve/pherc1667-two-faced/README.md) contains 296,339 polylines including reviewed faces and touching boundaries. It could support a future test of ink leaking across windings. These are geometry annotations and cannot be treated as ink truth.

## Prepare on a remote Linux CPU host

Use Python 3.12 with CPU PyTorch and requirements-cpu.txt. No dataset payloads are needed for test_paris.py. On the remote host, the planning command reads only the label file. The export command also requests the necessary public S3 chunks. No bucket mounts or mesh masks are required for this route. Run from this directory.

```sh
python test_paris.py
python paris.py paris96 --pool 2
python paris.py paris48 --pool 1
```

Choose the 9.6 µm run first if coverage and transfer size permit. Pool 2 averages each 2×2×2 block of level 1 before rounding. This is close to the intended 8–9 µm deployment regime. Pool 1 uses 4.8 µm voxels as a separate higher-resolution signal check. Don't present a 4.8 µm score as native 9 µm performance. The 96³ cube spans 0.922 mm or 0.461 mm respectively. One network consumes only that cube, with no mesh or label context at inference.

Review the printed plan before transfer. Check counts by class and split, conflicts, excluded locations and the unique chunk count. The first 65%, next 17.5% and last 17.5% by coordinate on the widest axis define regions. Split cuts use coordinates only. Purge boxes near their boundaries, leaving a full 96-voxel gap. Drop an entire linked scribble if it spans a cut. This cannot detect correlations that the annotations do not encode. Do not claim independent scribbles or external validation. If a class is absent, stop. With few separated positive regions, treat quantitative comparisons as pilot evidence only.

```sh
# Example cap on CT payload, only on remote CPU storage after reviewing the plan.
python paris.py paris96 --pool 2 --max-gib 8
python train_ink.py paris96/manifest.jsonl smoke --mode center --steps 2 --device cpu
```

The cap is for unique uncompressed CT chunks. The loader refuses an oversized plan before fetching them. Metadata, label files and network overhead are additional. Use a fresh directory on the first run. It contains the chunk cache, 96³ records, SHA-256 hashes, point IDs, coordinate ledger and split statistics. Keep these on remote storage. Use --resume to check completed records and retrieve missing or damaged chunks within the new invocation’s cap. Complete preparation before any paid GPU session. Move only plan.json, the manifest and cube files to GPU scratch storage, preserving the relative paths.

## Equal-budget test

[InkNet](ink.py) has 143,073 trainable parameters and a full-resolution detail path. Center-only training uses direct voxel labels. The second run applies one of 24 proper rotations to the input and sparse targets together. This tests orientation robustness without invented labels. Both use the same initial weights, crop order and center validation criterion. Every shuffled pass visits each training crop exactly once. Selection uses a seeded preview of up to 32 validation crops, with an extra crop if needed for both classes. Final comparison scores all validation crops.

1. Spend no credit until both CPU checks work on real records. Verify the current rate, storage costs, available balance and external stop mechanism. A training timeout does not terminate a rental.
2. In a future authorized session, budget 15 minutes to benchmark both modes. Use the slower measured updates per second from run.json after warm-up. Inspect GPU memory, input wait and whether a small repeated batch can be learned.
3. Use [budget.py](budget.py) with actual measurements. It leaves $1 of $5 unallocated, reserves 45 minutes at the end, splits the remaining time equally and discounts throughput by 25%. For illustration, $0.80/hour for five hours at 2 measured updates/sec permits 10,800 updates per arm. These are conditional numbers. No GPU rate or throughput has been observed.
4. Train two matched arms. Set STEPS and MINUTES from the calculator. Restart in fresh directories if a trial is interrupted. The scoring tool rejects different manifests, unequal updates and incomplete runs.

```sh
# Future GPU session only. Values below illustrate the calculator.
python budget.py --rate 0.80 --hours 5 --speed 2 --crops 1000
python train_ink.py paris96/manifest.jsonl base --mode center --device cuda --steps "$STEPS" --minutes "$MINUTES"
python train_ink.py paris96/manifest.jsonl rot --mode rotate --device cuda --steps "$STEPS" --minutes "$MINUTES"
python compare.py paris96/manifest.jsonl base/best.pt rot/best.pt --device cuda --freeze neural.json
```

Select by validation crop-balanced average precision and inspect the false positive rate near half recall. Compare against raw intensity and ink prevalence. If neither model beats both, stop. Freeze choices before using --split test --freeze neural.json. Check a second object, inspect consecutive text on matched renders, and measure bleed onto verified adjacent sheets before any readability claim. The [prior faint-ink study](../../LOG.md) already showed that improvement on one scroll can disappear on another. Allow extra GPU time only for a successful first pilot and a verified transfer dataset. No real ink score, GPU throughput or trained release is available yet.

## What is verified locally

test_paris.py builds an invented version-1 annotation file and synthetic chunk responses. It checks coordinate conversion, label conflicts under pooling, cross-chunk crops, proper rotation of sparse indices including padding, two CPU training modes, paired scoring and budget arithmetic. test_remote.py and test_infer.py check the alternative registration workflow's training API and Zarr inference. No real label file or CT chunk was fetched by these tests.
