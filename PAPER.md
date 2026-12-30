# Leaving the sheet: detecting winding switches during virtual unwrapping of carbonized scrolls

**A reproducible study of automatic sheet-switch detection, with geometry and CT through-sheet phase cues, a frozen benchmark, and a diagnostic that locates where the detector still fails.**

*Farzeen Ilyas Zargar — December 2026. Research note accompanying the Aurelian release. No new text is claimed.*

---

## Abstract

Digitally "unrolling" a carbonized Herculaneum scroll requires a surface tracer to follow one physical papyrus sheet through a crushed, multi-winding CT volume. When the tracer silently crosses from one winding to the next, the flattened image splices together unrelated surfaces: locally plausible, globally wrong, and dangerous for reading. We build and evaluate an automatic detector for these *sheet switches*. It combines multiscale geometric flank mismatch with a **through-sheet CT phase cue** — a change in the relative depth and shape of the CT density profile sampled along the surface normal — and scores each mesh vertex. We re-score the frozen SwitchBench-natural corpus under the official kit and reproduce our prior `CT + geometry` result exactly (47/213 hits, 10/122 gradual, at 0.158 false alarms per 100 mm). We then show three things. First, the model's peak-selection was over-smoothing: keeping the same model but reducing the score-field smoothing and the local-maximum footprint raises recall from 47 to **54 hits** (10 to **14 gradual**, 37 to 40 abrupt) at 0.225 false alarms per 100 mm, with the threshold still selected on out-of-fold development scores. The same pipeline varies by ±5 hits across forest seeds (44–55); an equal-weight seven-seed average scores 48 hits at 0.152 false alarms, and we report both. Second, a gradient-boosted variant recovers more of the hardest class still (**13 vs 10 gradual**) at higher false-alarm cost, and its alarm union with the tuned model is complementary but cannot be stably calibrated on the small development set. Third, a per-event diagnostic separates the two failure modes: the model is the bottleneck, not the peak-selection. Missed events carry a systematically lower model score than hits (median ≈ 0.52 vs 0.85), and only a minority are "close misses" that peak-selection could rescue. Automatic detection therefore still cannot replace a reviewer who follows the winding in the raw CT; it can only direct that review. The geometry-plus-CT detector, the benchmark replay, and the diagnostic are released with reproducible code.

## 1. Why sheet switches matter

Virtual unwrapping proceeds by tracing a surface through the volume and flattening it. The hardest failure is not a gross error but a *silent* one: the tracer drifts onto the adjacent winding and keeps growing, producing a mesh that is continuous in the grid but discontinuous in the object. Because the two windings carry different, physically unrelated text, an apparently readable column can be a splice. The mesh-review tool in this release (Aurelian / SheetGuard) lets a human mark these crossings and export a corrected mesh, but it requires a person to look at each suspected region in the CT.

Automatic detection, even if imperfect, would change the economics: it could rank regions for review, or flag a trace before it is flattened. The open question we address is: **how far does a purely automatic detector get, and where does it stop?**

## 2. Detector

The detector assigns each valid 20-voxel mesh vertex a score, then places alarms at local score peaks with physical suppression (1.392 mm). Scoring uses two families of cues.

### 2.1 Geometry cues

For radii `r ∈ {1, 2, 4, 7}` grid steps we compute the local surface normal from chords, then, along each axis, the flank mismatch that remains after cancelling constant bend: the angular bend between the two half-chords, their length imbalance, the out-of-plane offset of the extrapolated flanks, and an S-shaped transfer term that responds when the normals on opposite flanks rotate in opposite senses. Each is smoothed at two scales. This is the geometry-only model ("forest", 120 features).

### 2.2 Through-sheet CT phase cues

The novel cue exploits the volume itself. At each vertex we sample a **17-tap CT intensity profile along the local surface normal**. The papyrus layer appears as a density peak; when the traced surface crosses onto the neighbouring winding, that peak changes depth, width, or amplitude — a *phase drift* — even when the mesh bends smoothly. We z-normalize each profile and derive (i) contrast, (ii) the peak's centre via quadratic interpolation, (iii) profile shape moments (skew, bimodality), (iv) raw mean density and its spatial gradient across the surface, and (v) cross-profile alignment drift: how much a profile must shift to best match its neighbour at radii 1, 3 and 6 in both grid directions. These are concatenated with the geometry features (174 total).

### 2.3 Model and evaluation

Labels come from the SwitchBench-natural v0 corpus: confirmed transitions are positive, confirmed negative runs are negative. We fit a balanced Extra Trees classifier under a physical-group holdout: patches within 105 voxels are connected into five groups. A held-out patch is predicted by a model trained without its group — and, for a patch adjacent to several groups, without any of them — so no training geometry is near the evaluation patch. Thresholds are chosen on out-of-fold v0 scores to maximize hits under 0.36 false alarms per 100 mm, then applied unchanged to the v1 corpus. We re-score with the official `switchbench_kit`, including its event cap, false-alarm de-duplication and patch-block bootstrap.

## 3. Results

| Detector | All / 213 | Gradual / 122 | Abrupt / 89 | FA / 100 mm |
|---|---:|---:|---:|---:|
| Single-scale bend | 21 | 3 | 17 | 0.487 |
| Geometry ExtraTrees | 43 | 9 | 34 | 0.408 |
| CT + geometry (ExtraTrees) | 47 | 10 | 37 | 0.158 |
| **CT + geometry, tuned peaks** | **54** | **14** | **40** | **0.225** |
| CT + geometry, 7-seed ensemble | 48 | 10 | 38 | 0.152 |
| CT + geometry (HistGradientBoosting) | 47 | **13** | 34 | 0.292 |
| sheet-guard CT + geometry | 65 | 22 | 43 | 0.384 |
| OneSheet | 76 | 17 | 59 | 0.353 |

The tuned-peak selection is the clearest win: +7 hits and +4 gradual switches for a moderate false-alarm increase that remains well under the 0.36 calibration budget. All seven newly recovered events are added with zero lost: on the 85 truly held-out "new" patches the tuned detector scores 30 hits (8 gradual) versus 27 (7 gradual) for the frozen detector, so the gain is not confined to the development-shared patches. The gradient-boosted variant trades abrupt for gradual recall and spends more false alarms; it is a complementary detector, not a uniform win. Neither of our detectors approaches the two community baselines, and neither has been shown to change a reviewer's output.

### 3.1 Robustness to the forest seed

The headline 54 uses the original pipeline seed (42). Refitting the identical ExtraTrees recipe with six further seeds (1–6), choosing the cut on v0 out-of-fold scores under the same 0.36 budget, gives 44, 44, 45, 51, 55 and 45 hits at 0.110–0.262 false alarms per 100 mm: mean 48.3, range 44–55 (`switchbench/seed_sweep.json`). The 47→54 gain from tuned peak selection is a paired comparison on one fixed model and its scores, so it is unaffected, but the absolute 54 is the upper end of the seed spread. An equal-weight average of the seven out-of-fold forests (seed 42 plus 1–6) is smoother and more conservative: **48 hits (10 gradual, 38 abrupt) at 0.152 false alarms per 100 mm**, and on the held-out "new" patches 27 hits at 0.312 false alarms — the lowest false-alarm rate we obtain on that subset (`ct-ens_alarms.json`, row `ct-ens` in `summary.json`). Both the single tuned model and the ensemble are reported; a multi-seed average is the more stable operating point.

### 3.2 Complementary gradient-boosting alarms

HistGradientBoosting on the same 174 features misses different events: at its v0 out-of-fold operating point (cut 0.96, default peaks) it scores 47 hits with 13 gradual switches at 0.292 false alarms per 100 mm. Taking the **union** of the tuned ExtraTrees alarms and the HistGradientBoosting alarms adds coverage across both classes. However, the 54-event v0 out-of-fold corpus cannot resolve a two-dimensional threshold pair: the v0 max-hit plateau includes pairs that score anywhere from 48 to 63 on v1. At (ExtraTrees 0.74, HistGradientBoosting 0.96) the union reaches **63 hits (18 gradual) at 0.299 false alarms** and 35 held-out "new" hits at 0.312, while the pair that minimizes v0 false alarms on the same plateau scores 48. We therefore keep the single-model tuned result as the release detector and report the union as an exploratory, complementary direction rather than a calibrated claim.

![Four gradual winding switches recovered only by tuned peak selection](figures/tuned-peaks-montage.png)

Each panel shows one of the four newly recovered gradual switches: yellow marks the labeled switch and rose marks the tuned detector's alarm, which the frozen detector did not place within the match radius.

## 4. Where the detector fails: a per-event diagnostic

To decide whether to invest in the model or the peak-selection, we measured, for every one of the 294 confirmed v1 events, the maximum model score within the 1.0 mm match radius of the event.

| | n | local max score (mean / median / max) |
|---|---:|---:|
| Hit events | 47 | 0.846 / 0.848 / 0.981 |
| Missed events | 247 | 0.519 / 0.512 / 0.900 |

Of the 247 missed events, **31** have a local score at or above the frozen 0.7 cut — genuine "close misses" that a better peak-selection could in principle rescue — but **133** sit below 0.5 and 229 below 0.3. The model is systematically under-confident on the events it misses. Peak-selection is not the bottleneck; the features are.

![Local score at hit and missed events, and the number of misses above each threshold](figures/diagnostic-scores.png)

The per-event scores are saved in `switchbench/diagnostic.json`; `switchbench/diagnose.py` checks them against the saved alarm set and recomputes them exactly when the model predictions are present.

## 5. Discussion and limitations

- The CT phase cue roughly doubles recall over geometry alone while *lowering* false alarms (0.158 vs 0.408), which is the strongest single finding. Tuned peak selection (σ 0.8, footprint 3) adds a further 7 hits for 0.225 FA, still under the 0.36 budget. The residual gap to OneSheet and sheet-guard shows the current features miss most gradual switches.
- All thresholds are selected on development data; the v1 corpus is held out, but it is a single scroll (PHercParis4), and the v1 labels overlap v0 in construction. Results describe this corpus, not cross-scroll generalization.
- The v0 out-of-fold tuning set is small (54 counted events on 67 patches), so threshold selection is noisy: forest seeds span 44–55 held-out hits and the two-model alarm union spans 48–63 across thresholds that v0 cannot distinguish. Read every v1 number as an exploratory estimate on one scroll, not a calibrated guarantee.
- We tried and rejected several alternatives: richer hand-crafted CT features (raw density, peak interpolation, shape moments, spatial gradients) and longer-range cross-profile alignment (radii 9 and 12) both cost recall, and three neural-net variants — a perceptron with class weighting, one including the raw 17-tap profile, and one with balanced batch sampling — were all severely under-confident (0–3 hits). Under the physical-group holdout the positive signal is too sparse for these nets to generalize; tree ensembles remain the stronger fit for this small, imbalanced tabular task.
- A peak-footprint sweep (1–4) raises full-corpus recall as the footprint shrinks (56 hits at footprint 1 versus 54 at footprint 3), but the extra hits land on development-shared patches: the 85 truly held-out "new" patches stay at 30 hits while the false-alarm rate there rises from 0.579 to 0.891. We therefore keep footprint 3, the more conservative operating point.
- The detector emits alarms, not cuts. A warning alone leaves the editing work undone. We keep the reviewer-guided workflow as the primary tool and present this as its automatic pre-screener.
- No new text is read, and no claim about legibility is made.

## 6. Reproducibility

```sh
python3.12 -m venv env && . env/bin/activate
python -m pip install -r tools/requirements.txt
python tools/verify.py
bash switchbench/run.sh fetch   # downloads the upstream scoring kit and the patches
python switchbench/check.py
python switchbench/predict.py MESH_DIR --model switchbench/model_geo.joblib --out alarms.json
```

`python switchbench/timing.py MESH_DIR` reports the runtime budget. On a 783,586-vertex PHercParis4 patch (Apple M2, one process) geometry features take 2.5 s, model prediction 1.1 s and peak selection 0.05 s. The shipped models (`model_geo.joblib`, `model_ct.joblib`) are fitted on all of v0 and are intended for review-candidate generation on other meshes; `export_model.py` refits them from the cached corpus.

The `switchbench/check.py` path re-scores the saved alarm sets against the upstream kit and must reproduce the frozen table exactly. Regenerating the CT features and refitting the models requires the public S3 volumes, the native `vc_delta3d` decoder, and the SwitchBench-natural corpus (see `switchbench/README.md`). Code is MIT; scan-derived material is CC BY-NC 4.0.

## Acknowledgements

SwitchBench-natural labels and the scorer are by Colin Mark Robinson (scroll-audits). CT scans and surface predictions are from the Vesuvius Challenge and its contributors. Implementation and analysis were assisted by Claude and Codex.
