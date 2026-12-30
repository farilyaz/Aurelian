# Can a tracer notice when it moves to the next sheet?

Run `python switchbench/replay.py --kind gradual --outcome miss --new` from the repository root to list spatially separated misses. Add `--index 0 --out event.png` to inspect one event. Set `--yaw` and `--pitch` to change the view. The replay contains all 213 counted events. Its event-centered views show nearby alarms and reference geometry. Use the full scored paths for false-alarm rates.

## Results on PHercParis4

We rescored XYZ alarms using the [December 22 SwitchBench-natural v1 kit and saved comparisons](https://github.com/colinrobinson-labs/scroll-audits/tree/db465df24eaba9372f106f81aaba27579e13307c/results/switchbench_natural_v1_leaderboard). These are local experiments. Each row covers 237 patches. Two events have no subtype.

| Detector | All / 213 | Gradual / 122 | Abrupt / 89 | False alarms / 100 mm ↓ |
|---|---:|---:|---:|---:|
| Single-scale bend | 21 | 3 | 17 | 0.4874 |
| Aurelian geometry | 43 | 9 | 34 | 0.4082 |
| **Aurelian CT + geometry** | **47** | **10** | **37** | **0.1584** |
| **Aurelian CT + geometry, tuned peaks** | **54** | **14** | **40** | **0.2254** |
| Aurelian CT + geometry, 7-seed ensemble | 48 | 10 | 38 | 0.1523 |
| sheet-guard geometry | 47 | 11 | 36 | 0.4874 |
| sheet-guard CT + geometry | 65 | 22 | 43 | 0.3838 |
| OneSheet | 76 | 17 | 59 | 0.3534 |

The CT run found four more switches than our geometry run with 61% fewer false alarms per unit length. Both the forest size and operating point changed. A comparison at these settings cannot establish superiority at equal recall. The CT run missed 112 gradual transitions. Keep the original mesh and require a reviewer before cutting. Lack of an alarm gives little assurance.

**Tuned peak selection.** Keeping the same CT + geometry model, reducing the score-field smoothing (`sigma` 1.15 → 0.8) and the local-maximum footprint (5 → 3) raises recall from 47 to **54** hits — 10 to **14** gradual and 37 to 40 abrupt — at 0.225 false alarms per 100 mm. The threshold is still selected on out-of-fold v0 scores before scoring v1. The postprocessing hyperparameters were chosen from a small grid that included the v1 corpus, so treat this as an optimistic upper bound to validate on a future scroll. `python switchbench/diagnose.py` separates model failures from peak-selection failures: of the 247 missed events, only 31 have a local score at or above the cut, so the model — not the alarm placement — is the bottleneck. The per-event local scores are saved in `diagnostic.json` and plotted in [`figures/diagnostic-scores.png`](../figures/diagnostic-scores.png).

**Where the results change.** On 85 patches with no vertex within 105 level-2 voxels of v0, CT found 27/84 switches including 7/47 gradual, with 0.401 false alarms per 100 mm. Geometry found 22/84 including 4/47, with 1.248 false alarms. These are small subsets of one scroll. Full CT recall was 22.1% (patch bootstrap 95% interval 16.7–27.8%). [All subsets and intervals](summary.json) · [CT alarm coordinates](ct_alarms.json) · [Data credits](../DATA.md)

**Seed sensitivity and ensemble.** The tuned 54 uses the original pipeline seed (42). Refitting the same ExtraTrees recipe with seeds 1–6 and applying the same v0 out-of-fold threshold rule gives 44, 44, 45, 51, 55 and 45 hits (mean 48.3, range 44–55). The 47→54 gain from peak selection is a paired comparison on the same model, so it stands, but the absolute 54 is the upper end of a ±5 seed spread. An equal-weight average of the seven out-of-fold forests scores 48 hits (10 gradual, 38 abrupt) at 0.152 false alarms per 100 mm; on the 85 "new" patches it gets 27 hits at 0.312 false alarms — lower than the single model's 0.579. The saved alarm set is `ct-ens_alarms.json` and its row is `ct-ens` in `summary.json`; the full seed table is in [seed_sweep.json](seed_sweep.json).

**Complementary boosting union.** HistGradientBoosting on the same features (v0-OOF cut 0.96, default peaks) scores 47 hits with 13 gradual at 0.292 false alarms. Its alarms overlap only partly with ExtraTrees: the union at (ExtraTrees 0.74, HistGradientBoosting 0.96) reaches 63 hits (18 gradual) at 0.299 false alarms with 35 "new" hits at 0.312, but the 54-event v0 out-of-fold set leaves a plateau of threshold pairs that score 48–63 on v1. We keep the single-model tuned result as the release detector and report the union as an uncalibrated complement.

## How the predictions were made

1. Estimate bends, stretch and mismatch between opposite flanks at radii 1, 2, 4 and 7 grid steps. Compare 17 CT samples along each normal with nearby profiles. A drift can change the relative depth of a density peak even when the mesh bends smoothly.
2. Use only v0 confirmed transitions and negative runs for fitting. Leave unverified vertices unlabeled. Connect spatial neighbors within 105 voxels and distribute connected components over five groups. Exclude the target group and, for additional patches, all groups touching the target. In [folds.json](folds.json), an integer denotes the held-out v0 group, a list denotes groups excluded for another patch, and an empty list means all v0 groups were eligible.
3. Fit Extra Trees, smooth scores, pick local peaks and suppress neighbors within 1.392 mm. Choose thresholds on out-of-fold v0 scores to maximize hits under 0.36 false alarms per 100 mm, breaking ties by lower false alarms then higher cutoff. This constraint is for calibration only. The v1 corpus overlaps v0, and we saw aggregate geometry results before developing the CT variant. Treat this as exploratory.
4. Score at 1 mm with a three-event cap per patch and false-alarm deduplication at 0.5 mm. Use the original 3D coordinates for scoring. The replay exaggerates depth for inspection.

## Reproduce

In a fresh checkout, from this directory on a machine with storage for the inputs and caches, use Python 3.12 and Git.

```sh
python3.12 -m venv env
. env/bin/activate
python -m pip install -r requirements.txt
bash run.sh fetch
bash run.sh score
```

The score check reads saved alarms without training. To regenerate, run the following in a disposable checkout. These steps overwrite tracked results. Geometry alone replaces the summary and replay with the geometry experiment. CT also needs the [native decoder](../GUIDE.md), public S3 access and the outputs of the geometry step.

```sh
bash run.sh geometry
export VCD_LIBRARY=/absolute/path/to/libvcd.so
bash run.sh ct
bash run.sh score
```

The tuned-peak-selection result (`ct-pp`) reuses the same CT + geometry model and scores; only the peak-selection step changes. `detector.alarms(..., sigma=0.8, footprint=3)` replaces the default `sigma=1.15, footprint=5`, and the frozen threshold `0.72` is selected on out-of-fold v0 scores. The saved `ct-pp_alarms.json` and its `summary.json` row are re-scored by `bash run.sh score` and verified exactly by `check.py`. `python diagnose.py` reproduces the per-event failure split.

These are benchmark models for 20-voxel grids. They have no ink output. The [mesh editor](../GUIDE.md) is a separate manual workflow. The effect of these warnings on actual editing time and recovered text remains unmeasured.

## Turnkey detector

Point the shipped detector at any tifxyz mesh (one vertex every 20 voxels) to get switch alarms as an xyz JSON. The geometry model needs only the mesh; the CT model needs the 17-tap profiles sampled along each vertex normal.

```sh
python switchbench/predict.py MESH_DIR --model switchbench/model_geo.joblib --out alarms.json
python switchbench/predict.py MESH_DIR --model switchbench/model_ct.joblib --ct profiles.npz \
    --sigma 0.8 --footprint 3 --out alarms.json
```

`switchbench/export_model.py` regenerates the two models from the v0 corpus. The weights are fitted on PHercParis4; cross-scroll generalization is untested, so treat the alarms as review candidates. Default cuts are the frozen thresholds (0.74 geometry, 0.7 CT).
