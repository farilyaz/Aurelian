# Can a tracer notice when it moves to the next sheet?

[Download the interactive replay](https://github.com/farilyaz/PapyrusDrift/raw/refs/heads/main/switchbench/explorer.html) and open the saved HTML locally. Drag a surface to look along the fold. Switch from gradual hits to misses, then filter to patches away from training geometry. The reference markers explain the score. A real tracer would see only the warnings. All 213 counted events are included. This event-centered view cannot show the overall false-alarm rate.

## Results on PHercParis4

We rescored XYZ alarms using the [December 22 SwitchBench-natural v1 kit and saved comparisons](https://github.com/colinrobinson-labs/scroll-audits/tree/db465df24eaba9372f106f81aaba27579e13307c/results/switchbench_natural_v1_leaderboard). These are local experiments. Each row covers 237 patches. Two events have no subtype.

| Detector | All / 213 | Gradual / 122 | Abrupt / 89 | False alarms / 100 mm ↓ |
|---|---:|---:|---:|---:|
| Single-scale bend | 21 | 3 | 17 | 0.4874 |
| PapyrusDrift geometry | 43 | 9 | 34 | 0.4082 |
| **PapyrusDrift CT + geometry** | **47** | **10** | **37** | **0.1584** |
| sheet-guard geometry | 47 | 11 | 36 | 0.4874 |
| sheet-guard CT + geometry | 65 | 22 | 43 | 0.3838 |
| OneSheet | 76 | 17 | 59 | 0.3534 |

The CT run found four more switches than our geometry run with 61% fewer false alarms per unit length. Both the forest size and operating point changed. A comparison at these settings cannot establish superiority at equal recall. The CT run missed 112 gradual transitions. Keep the original mesh and require a reviewer before cutting. Lack of an alarm gives little assurance.

**Where the results change.** On 85 patches with no vertex within 105 level-2 voxels of v0, CT found 27/84 switches including 7/47 gradual, with 0.401 false alarms per 100 mm. Geometry found 22/84 including 4/47, with 1.248 false alarms. These are small subsets of one scroll. Full CT recall was 22.1% (patch bootstrap 95% interval 16.7–27.8%). [All subsets and intervals](summary.json) · [CT alarm coordinates](ct_alarms.json) · [Data credits](../DATA.md)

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

These are benchmark models for 20-voxel grids. They have no ink output. The [mesh editor](../GUIDE.md) is a separate manual workflow. The effect of these warnings on actual editing time and recovered text remains unmeasured.
