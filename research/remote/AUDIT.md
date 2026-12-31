# Should we spend the $5? • December 29, 2026

**Wait for a real CPU run before spending.** The private pipeline is ready for a remote CPU trial. The local evidence establishes software behavior on synthetic data and availability of metadata. It establishes neither real-data performance nor that the training budget can produce legible text. No model has been trained on the Paris4 labels here.

## What the source actually describes

The [official versioned parser](https://github.com/ScrollPrize/villa/blob/c9ca2dc52a7a47ba0df2bfef377639e4b96f16a1/vesuvius/src/vesuvius/ink_detection/paris4_3d_gambiarra/labels.py) expects keyed version-1 VC3D collections, globally unique positive numeric IDs, finite numeric level-0 XYZ triples and separate ink/noink collections. We now enforce source identity and scale, four or more points per class, duplicate coordinate rejection and the original 160-voxel context check. We validate the official SHA-256 before parsing the real file. The [VC3D serializer](https://github.com/ScrollPrize/villa/blob/c9ca2dc52a7a47ba0df2bfef377639e4b96f16a1/volume-cartographer/core/src/PointCollections.cpp) describes point links. Our implementation treats these as an undirected graph, rejects missing endpoints, and excludes entire components crossing split cuts. This is stricter than the reference trainer, which uses all points. Verify any unexpected link conventions before changing the parser.

The [annotation card](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/README.md) defines integer indices at voxel centers. Reverse XYZ to ZYX. The continuous level-1 coordinate is (q0 − 0.5)/2. Our target is the nearest output voxel, with half-integer ties toward the higher index. For pooling factor s, use floor((q1 + 0.5)/s). For s=2 the output center is at 2i+0.5 in level 1. We average the matching eight CT values before rounding. This is a custom 9.6 µm training representation. It is neither native 9.362 µm nor the 4.8 µm reference pipeline. Do not mix the two scales within a fitted model. At 9.6 µm, quantization error can reach 4.8 µm per axis. Verify the actual conflict rate before choosing this route.

Level-1 shape is 37892 × 16347 × 16347. Reject points out of bounds and discard incomplete edge cubes. Quantile cuts are derived from position only. One full crop separates accepted regions. Merge identical target voxels, reject both labels at conflicting voxels, and count points close to crop faces. Valid coverage can shrink sharply. Do not choose a split by the observed test performance. Do not compare results across resolution variants as if the surviving sites were identical. The same source scroll, even with spatial separation, is internal evidence only.

## Independent data inventory

[Exact object URLs and Xet identifiers](source-pins.json) • [Native and aligned segment pairings](sources.json) • [Mesh candidates](native.json) • [Original evaluation metadata](evaluation.json). URLs in public buckets can change. Xet identifiers pin exact listed objects and are not ordinary SHA-256 checksums. For Zarr listings, a metadata hash pins the descriptor only. The tree's chunks are not all verified. Preserve actual downloaded hashes and manifest before training. The JSON inventory can be refreshed with pin_sources.py, verify_sources.py and evaluation.py in a disposable checkout. Compare changes before adoption.

| Object | Role and evidence | Eligibility and limits |
|---|---|---|
| PHercParis4 | [Direct labeled samples](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_paris4_3d_4.8um_gambiarra) and [raw L1 metadata](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/1/.zarray) | Pilot train/val/test. The 9 µm Paris4 renders and earlier SwitchBench examples are from the same object. The [reference model](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra) saw every point, so its weights must stay out of this holdout. |
| PHerc0139 | [Native9](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/native9-scrollprizeorg-21slices) has five paired segments. [Raw metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/.zarray) | First independent object if the Paris4 checkpoint stays frozen. Do not train on w035/039/040 until that evaluation is archived. All five have aligned counterparts. Two mesh candidates per segment require the checks in REMOTE.md. |
| PHerc0814, PHerc1667 | [Aligned ~9 µm labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/aligned-scrollprizeorg-21slices) with named objects and surfaces | Additional distinct transfer objects. Need verified mapping to raw CT, actual mask inspection and grouping by physical area. [Two-faced PHerc1667](https://huggingface.co/buckets/scrollprize/datasets/resolve/pherc1667-two-faced/README.md) is geometry only. Useful for adjacent-sheet analysis, never an ink label. |
| PHerc0841 | [Three labeled segment directories](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/841) with paired TIFFs, masks and coordinate grids | Distinct object. Its w00 metadata includes negative z and an acquisition descriptor. Resolve the frame before use. Earlier research already inspected reference models on this object. Treat it as development evidence. |
| 0009b, 0500p2, MAN5 | [Additional official data](https://huggingface.co/buckets/scrollprize/datasets/tree/ink) with six to eleven relevant objects per folder, individually listed in source-pins.json | Candidates only. Confirm canonical object identity, scan, label version, registration, terms and provenance before considering admission. File names do not establish independence. |
| 13 official evaluation objects | All primary Zarr descriptors checked. Nine at 9.362 µm and four at 8.64 µm. [Listed IDs and coordinates](evaluation.json) | Keep every reconstruction of all 13 out of our training pipeline, including caches, self-supervision and teachers. This conservative choice is stricter than the official upper-third reservation. The listed z extents approximate inference sizing only. |

The [Paris4 labels' MIT notice](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/LICENSE) covers the annotation release. The two-faced card declares MIT. The [organizers' data terms](https://scrollprize.org/data#licenses) default to CC BY-NC 4.0 unless asset-specific terms supersede them. Preserve credit to Angelotti et al. and the Vesuvius Challenge, changes and attribution links. Check any pre-2025 DLS EduceLab material separately. The 9 µm card does not establish a more permissive license. No license for a model automatically covers its training data. Confirm per-asset terms before releasing data or weights.

## Remote CPU checklist

No GPU, account token or paid service is needed by these scripts. The host itself should already be available without starting a paid job. Never run dataset preparation on this Mac. Use a clean remote Linux CPU environment with Python 3.12, a suitable CPU PyTorch build and requirements-cpu.txt. Keep raw data, logs, locks, outputs and checkpoints outside the repository. Run from submission/remote.

```sh
python ready.py --scratch /scratch
python test_audit.py
python test_paris.py
python test_baselines.py
python test_infer.py
python paris.py /scratch/p96 --pool 2
python paris.py /scratch/p48 --pool 1
```

The first command checks the environment only. The last two read the hash-checked annotation JSON and calculate the plans without CT payloads or output files. Compare split counts, occupied crops per class, linked exclusions, merged sites, conflict rate and boundary losses. Avoid a data-starved trial. If 9.6 µm has adequate occupancy, choose it before viewing validation scores because it approximates target resolution. Otherwise record why the higher-resolution option is needed. No real plan totals are known here.

Each unique chunk contributes exactly 2 MiB of uncompressed payload. Each raw cube contributes 884,736 bytes. The planner budgets additional space for labels, NPZ headers, hashes, cache entries and 1 GiB of working headroom. Inspect both available disk and transfer prices. Eight GiB below is an example ceiling, never an assertion about actual size. No automatic paid retries.

```sh
python paris.py /scratch/p96 --pool 2 --max-gib 8
# Only when resuming, issue the same command with --resume
python paris.py /scratch/p96 --pool 2 --max-gib 8 --resume
python ready.py --scratch /scratch --manifest /scratch/p96/manifest.jsonl
python baselines.py /scratch/p96/manifest.jsonl --freeze /scratch/controls.json
python train_ink.py /scratch/p96/manifest.jsonl /scratch/smoke --mode center --steps 2 --device cpu
```

The cap applies to remaining unique CT payloads per invocation. It excludes the label JSON, metadata, protocol overhead and bytes lost in interrupted transfers. Check remaining allowance on every restart. The output path and scratch filesystem must support locking and atomic rename. Resume verifies the plan, cube digests and needed cached chunks. It skips good records and repairs damaged ones. A preexisting manifest is set aside during repair. A crash before plan creation needs a fresh path. Local hashes detect later corruption but cannot establish upstream chunk authenticity. The ready command checks all cubes, counts, site maps, duplicate CT content, source IDs, physical overlap, linked groups and the plan digest. It does not compute model scores. Exit 2 means review the host or warnings before proceeding. Fewer than five crops supporting either class, one crop carrying over 25% of sites or more than 40% of sites within four voxels of an edge are triage heuristics.

Move only plan.json, manifest.jsonl and cube-*.npz for training. Recheck integrity on the destination. Keep the original CPU environment for baseline validation replay. Compare the validation signal with [six frozen controls](BASELINES.md). Look at point AP, crop-balanced AP and false positives near half recall. A blank score mean is not an error rate. Avoid spending when apparent predictive power is confined to a single location, an edge artifact or mislabeled blanks.

## Training and the decision to proceed

Use [the five-hour procedure](PARIS.md) only after new authorization. Budget from actual warm-up throughput, storage charges and a hard external stop. Each shuffled epoch sees every crop once. Within each class, average over sites in the crop then weight by inverse frequency of crops containing that class. This balances classes over a complete pass. It does not create additional independent examples. Both neural trials share one seeded validation preview with both classes represented. Freeze the validation comparison before inspecting test results.

```sh
python compare.py /scratch/p96/manifest.jsonl base/best.pt rot/best.pt --freeze /scratch/neural.json
# After final choices, run these once on the original frozen inputs
python baselines.py /scratch/p96/manifest.jsonl --freeze /scratch/controls.json --split test
python compare.py /scratch/p96/manifest.jsonl base/best.pt rot/best.pt --freeze /scratch/neural.json --split test
python ledger.py /scratch/p96/manifest.jsonl "$SELECTED_CHECKPOINT" /scratch/ledger
```

Select by validation crop-balanced AP. Require improvement over the strongest simple control on held-out data with comparable blank errors before claiming progress. The threshold is chosen on validation and retained for the neural test. Report test prevalence, class counts and the actual achieved recall. Avoid any second selection using test. The lock binds code, manifests, run records and checkpoints. The ledger reports conservative full training coverage and diagnostic regions as half-open Level 1 ZYX boxes. It is not evidence of release rights.

## From point scores to readable lines

1. Freeze a single checkpoint, normalization, tile stride and rendering protocol. Demonstrate signal on a different object. On verified PHerc0139 areas, keep labels and geometry strictly for downstream measurement. [transfer_ink.py](transfer_ink.py) checks the frozen Paris4 selection, pooled 9.6 µm provenance, 9.362 µm target identity and registration reports. It scores every supplied native row as external evidence, regardless of its internal split. Use it before any PHerc0139 fine-tuning. The two-manifest path has only been tested with invented inputs.

   `python transfer_ink.py /scratch/p96/manifest.jsonl /scratch/neural.json "$SELECTED_CHECKPOINT" /scratch/native/manifest.jsonl`

    Retraining there changes its status to development data.
2. Measure localized response on verified recto and adjacent blank-sheet controls. Compare the same narrow slab and contrast settings with a strong public reference on held-out objects only. Review blinded paired renders with a papyrologist. Record contiguous legible spans and neighboring bleed. Never fill missing letters by language-model inference.
3. The [official rules](https://scrollprize.org/prizes#3d-ink-detection-prize) limit each inference crop to 2.5 mm per side and prohibit outside information apart from named exceptions. At 8.64–9.362 µm our cubes span 0.829–0.899 mm. No segmentation enters inference. Apply identical settings on every object. Our anchored overlapping tiles use weighted averages. A pilot ROI can touch neighboring source voxels within its contributing crops. Read bounds are shown before execution.
4. On a remote host, inspect inference size before running. For a 256³ diagnostic window beginning at the specified coordinates, use the actual metadata pitch. Remove --plan only on a verified local array and approved compute. Small windows test performance and localization. They do not establish legibility across a scroll.

```sh
python infer.py "$ARRAY" "$SELECTED_CHECKPOINT" /scratch/roi.zarr --z 3000 3256 --y 3000 3256 --x 3000 3256 --um 9.362 --plan
```

The full upper thirds of the 13 original arrays would need about 16.42 million tiles and 22,484 GiB of uncompressed float32 output at current stride. Avoid wholesale inference. Actual time, sparse storage and compression are unknown. The judges can run a z-range themselves. Only consume outputs marked complete. Verify missing-chunk semantics in a trusted mount before inference.

5. The organizers expect at least ten consecutive letters on one or two lines in each of at least five reserved regions. They assess readable content, not point metrics. By January 10, 2027 at 11:59 pm Pacific the submission needs reproducible code, weights, whole-volume or z-range inference instructions, method description, all training regions and compliant public releases of training data, model and code. A private draft alone is ineligible. This audit does not authorize publication or submission.
