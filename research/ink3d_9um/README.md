# Ink3D-9um — hybrid 3D-stem + 2D U-Net ink detector

A compact **6,320,130-parameter** detector for the public 9 µm **surface-volume** ink task. It takes a 21×128×128 cube sampled around an annotated surface, fuses local depth with a learned softmax attention over Z plus a max-over-Z branch, and predicts a 128×128 ink probability map. It was trained from scratch on the public `ink_9um` labels across four scrolls (PHerc0139, PHerc1667, PHercParis4, PHerc0814).

**No new text or letters are claimed.** This is a surface-rendered ink detector, **not** a raw-CT crop-only model for the $150k 3D Ink Detection Prize; its unseen-scroll transfer is also negative/weak (see below).

![Training loss and validation progression](loss_and_metrics.png)

## What is released here

- `checkpoints/best_valmask.pt` — selected by validation-mask macro AP (step 21,000); primary model.
- `checkpoints/last.pt` — final step 165,000 (overfit/control).
- `code/` — training, data staging, evaluation, ensemble selection, PHerc0841 cross-scroll test and standalone inference CLI (`ink3d_infer.py`). `code/README.md` gives the pipeline order.
- `metrics/` — final no-TTA evaluation JSONs, full validation-mask evaluation, validation-only ensemble-selection phase, history/summary, and the PHerc0841 cross-scroll result.
- `dataset.md`, `polarity_audit.json` and `polarity_audit.png` — coverage and intensity-polarity audit.
- `REPORT.md` — assembled report with all tables and caveats; `loss_and_metrics.png` — loss/metrics progression figure.
- `3d_prize_volumes.json` and `3D_PRIZE_GROUNDWORK.md` — audit of the 13 first-listed volumes for the 3D Ink Detection Prize (no model claim).

## Training recipe (final retry)

- **Data:** all 29 public `ink_9um` representations. 10,697 complete 128×128 training tiles from 26 representations across 4 scrolls. Whole-winding holdouts: `pherc0139-w043` (53 tiles), `pherc1667-w031` (247), `phercparis4-w09` (466). Validation masks: `pherc0139-w016` (19 tiles), `pherc0814-46527` (15), `pherc1667-w029` (26), plus 22 extra background-only tiles for complete validation-mask coverage. See `dataset.md`.
- **Input:** aligned 2.4 µm level-2 surfaces: source planes 13:97 mean-pooled 4× to 21 slices; native 9.362 µm level-0 surfaces: planes 4:25. Annotation plane is index 10 of 21. Random 17-of-21 z window, flips/rot90, gain/bias/per-plane z scale/noise, 10% polarity inversion, and robust-MAD normalisation per 17-slice crop.
- **Model:** Conv3d×2 + InstanceNorm3d + LeakyReLU stem (16 channels), softmax attention over depth concatenated with max over depth (32 channels), then a 4-level 2D U-Net (32/64/128/256, bottleneck 384, GroupNorm+SiLU).
- **Loss/optimiser:** masked label-smoothed BCE (0.5) + 0.25 soft Dice; AdamW lr 1e-3, weight decay 1e-4, warmup 1,000, cosine floor 2%, batch 32, scroll quotas 0139/1667/Paris4/0814 = 15/11/5/1, seed 42, 6 h wall clock on one RunPod RTX A4500 20 GB ($0.19/hr). 165,288 steps.

## Final metrics (no TTA; pixel-level over complete 128×128 tiles)

Model selection used only the three validation-mask groups. Primary checkpoint = step 21,000.

| Metric | Validation masks (macro) | Held-out windings (macro) |
|---|---:|---:|
| Pixel average precision | **0.7448** | **0.7967** |
| AUROC | **0.8602** | **0.8813** |
| Balanced accuracy | **0.7844** | **0.8047** |

Per group (best checkpoint, no TTA):

| Group | n px | positive px | AP | AUROC | bal. acc. |
|---|---:|---:|---:|---:|---:|
| valmask: pherc0139-w016 | 166,028 | 41,253 | 0.6403 | 0.8390 | 0.7672 |
| valmask: pherc0814-46527 | 148,727 | 60,127 | 0.8381 | 0.8828 | 0.7984 |
| valmask: pherc1667-w029 | 278,055 | 88,034 | 0.7562 | 0.8588 | 0.7876 |
| holdout: pherc0139-w043 | 433,168 | 193,692 | 0.8622 | 0.8828 | 0.7947 |
| holdout: pherc1667-w031 | 2,621,780 | 624,019 | 0.7092 | 0.8476 | 0.7779 |
| holdout: phercparis4-w09 | 5,238,005 | 1,487,875 | 0.8186 | 0.9134 | 0.8414 |
| **Pooled all pixels** | **8,885,763** | **2,495,000** | **0.7893** | **0.8909** | **0.8172** |

- **Complete validation masks** (adding 22 background-only tiles outside supervision regions): macro AP **0.6799**, AUROC **0.8520**, balanced acc **0.7809**.
- **Last checkpoint (step 165,000, no TTA):** validation macro AP 0.6876, held-out macro AP 0.7653. Training loss fell throughout (total 0.84→0.68; BCE 0.68→0.59; Dice 0.64→0.36) while validation peaked around 45–60 min and declined: overfitting after ~1 h. Step 30,000 had the highest held-out macro AP (0.8163) but a lower valmask macro AP (0.7294) than step 21,000, which is the pre-specified selection criterion.
- **Baselines** (same pixels, per-tile z-scored intensity or z high-pass): AUROC **0.47–0.54** on every group; AP 0.24–0.48. The model is well above these simple controls.

## Negative findings and corrections

- **Unseen scroll PHerc0841 w00** (never in training; 6 frozen crops from `../remote/runs/2026-12-30-841-prospective/report.json`, 4.68 µm surface pooled to 9.36 µm, 21 slices): pooled AP **0.1336**, AUROC **0.5777**; crop macro AP 0.1921 / AUROC 0.3815. Three crops had zero ink pixels; per-crop AUROC among the three ink-containing crops ranged 0.085–0.632 (one strongly inverted). **Ink3D is not shown to generalise to unseen scrolls out of the box.** Result: `metrics/ph0841_cross_scroll.json`.
- **TTA correction:** 4-flip TTA JSONs from the run used flips on inputs without inverse-flipping predictions before averaging, so TTA/ensemble-TTA numbers were invalid and are not published here. `code/final_eval.py`, `code/ensemble_eval.py`, `code/eval_ph0841.py` and `code/ink3d_infer.py` now apply the inverse flip. Published metrics are no-TTA.
- **Ensemble selection phase (valmask only, no TTA)** was valid and showed 7-checkpoint average 0.7548 vs 0.7448 single-best macro AP, but its holdout/full evaluation was not rerun after discovering the TTA bug; no ensemble holdout gain is claimed (`metrics/ensemble_selection.json`).
- **Polarity audit:** ink is brighter than background on the annotation plane in 24/26 training representations (median per-segment contrast +0.5 to +8.9 uint8; PHerc0814 inverted at −10.0). Raw intensity remains near chance after per-tile z-scoring; see `polarity_audit.png`.

## Quick inference

```sh
# one cached 21x128x128 uint8 cube (TTA now applies inverse flips)
python code/ink3d_infer.py --ckpt checkpoints/best_valmask.pt --cube-npy tile.npy \
    --out-npy prob.npy --out-png prob.png

# selected tiles of a public S3 segment (tiles-json: [{"r":..,"c":..}, ...])
python code/ink3d_infer.py --ckpt checkpoints/best_valmask.pt --segment phercparis4-w09 \
    --tiles-json tiles.json --sources code/sources_full.json --out-npy prob.npy
```

Requires Python 3.12, torch, numpy, requests, scikit-learn, numcodecs, pillow. The full training/eval pipeline order is in `code/README.md`; the data are public `ink_9um` labels (Hugging Face bucket `scrollprize/datasets`) and public S3 surface volumes.

## Licence and attribution

Code in this repository is MIT. The checkpoints and derived scan metrics are released under **CC BY-NC 4.0** with the Vesuvius Challenge data attribution in `../DATA.md`; they were trained on the public `ink_9um` labels and public surface volumes. No endorsement by the organisers is implied.
