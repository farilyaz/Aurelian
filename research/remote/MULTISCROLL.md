# Research experiment for cross-scroll ink transfer

The 143,073-parameter Paris4 model is an executed single-scroll baseline. It saw 1,068 unique training cubes and 5,225 labeled voxel centers, including 1,256 ink sites. Eight passes gave 8,544 updates per arm. More passes on these cubes cannot create independently labeled material. The selected checkpoint scored 0.573 point AP versus 0.702 for local texture logistic regression on the Paris4 holdout. The texture model's AP on PHerc0139 w041 was 0.167 versus 0.174 for raw intensity. This motivates training across acquisitions and measuring transfer separately from internal validation.

## Data and split

| Source | Use | Status |
| --- | --- | --- |
| PHercParis4 9.6 µm pooled | Same pinned training, validation and diagnostic test as the pilot | Real extraction and training previously verified. Restage on the next approved host. |
| PHerc0139 native 9.362 µm | Train on w035, w039 and w040. Validate on w041. Use w044 as a secondary within-object diagnostic only. | Held-out render-to-CT correlations passed on w035, w039 and w041. Crop and class coverage are checked before mixed training. |
| PHerc1667 aligned ~9 µm | Freeze a third-scroll evaluation, with no fine-tuning or threshold adjustment there | w029 passed render-to-raw registration on 120 held-out profiles, with median correlation 0.9993 and 10th percentile 0.9910. Require another registered winding and both classes before evaluating. |

Treat the two training sources as distinct acquisitions. Choose both classes from reviewed supervision masks and keep every unknown voxel outside the loss. Count crops, ink sites and blanks per scroll and per region. Nearby labeled voxels are correlated. No training area overlaps the official evaluation objects listed in evaluation.json. Inspect exact physical frames before any entry. [Sources and licensing](AUDIT.md)

## Reproducible research comparison

1. Prepare the nominated sources on an existing remote CPU host and check registration, split occupancy and raw crop hashes before provisioning training. Native records use center-only supervision. Review intended recto placement and candidate masks before admitting them to training.
2. Use the same architecture, total optimizer updates and augmentation policy for the Paris4-only control and the mixed run. In the mixed run, alternate acquisitions per update, shuffle crops within each, and balance occupied positive and negative crops within each acquisition. Average validation loss over acquisitions so denser masks cannot dominate checkpoint selection. Report classes and sample counts, per-scroll AP and crop-balanced AP, and the frozen operating point.
3. Compare both models and the texture and intensity controls on the untouched third scroll. Show fixed-contrast images and adjacent-sheet false positives. Handle reader review separately from inference. Keep validation, diagnostic within-scroll tests, and external results visibly separate. Do not submit the ink model as a performance improvement unless the external gain survives. The current December release is PapyrusDrift.
4. The official Progress Prize guidance favors reproducible numerical improvements and real before-and-after evidence across scrolls. This experiment tests whether acquisition diversity addresses the failure we observed. [Official Progress Prize criteria](https://scrollprize.org/prizes#progress-prizes)

## Prepare and run

The metadata index can be built on a local machine with `python label_index.py mask-index.json`. It enumerates public bucket metadata and maps mask chunks with the same documented object hash and size to one path in the same array. Pass the index to the two remote preparation commands to avoid repeatedly fetching identical masks. Run the dataset commands on the remote Linux host. Confirm sufficient class coverage and registration before reserving GPU time.

```sh
python paris.py paris96 --resume --pool 2 --max-gib 32 --workers 12 --window 16
python transfer_native_http.py native --max-gib 9 --crops 24 --val-crops 8 --segments w041 w035 w039 w040 --workers 8 --label-index mask-index.json
python prepare_1667.py external --crops 8 --segments w029 w031 w023 --workers 8 --label-index mask-index.json
python mixed_manifest.py paris96/manifest.jsonl native/manifest.jsonl mixed
python train_ink.py mixed/manifest.jsonl mixed-center --steps 8544 --minutes 45 --device cuda --mode center
python evaluate_1667.py mixed/manifest.jsonl mixed-center/best.pt runs/2026-12-29-a5000/center/best.pt external/manifest.jsonl held-out --device cuda
```

The manifest assembler requires both sources to share a filesystem and links existing files so it does not duplicate the cubes. It checks native segment identity and registration report hashes, verifies source record hashes, rejects duplicate files across sources and applies the existing spatial exclusions separately in each coordinate frame.

The native and external preparation commands accept `--resume` after interruption. They verify saved crop and registration hashes before reuse. PHerc1667 uses the w029 validation mask where available and the reviewed supervision mask on the other windings. Those labels remain external to every model and threshold fit. [Villa dataset mask selection](https://github.com/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/ink_detection/data/dataset.py#L519-L529)

`test_mixed.py` exercises two-source training on generated records, equal optimizer update counts, overlap rejection, and threshold freezing across two volumes. `test_audit.py` compares windowed, parallel, and serial Paris4 preparation. These tests validate code behavior. The held-out result remains pending.
