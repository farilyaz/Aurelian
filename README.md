# Aurelian

**Repair a winding, flatten a patch, and measure what the ink detector recovers.** Aurelian is a Python research toolkit for the Vesuvius Challenge. It carries scan coordinates from axial inspection through corrected tifxyz export and local UV fitting. Its ink experiments measure transfer across scrolls.

Named in honor of the Roman emperor Aurelian, whose coinage bears the title *Restitutor Orbis*, “Restorer of the World.” The name reflects our aim of recovering a durable record from the carbonized Herculaneum scrolls. [Aurelian coin in the University of Birmingham collection](https://mimsy.bham.ac.uk/detail.php?f=culture&record=572&s=&t=objects&type=browse)

[Run the tools](GUIDE.md) · [Complete experiments index](EXPERIMENTS.md) · [Research and limitations](RESEARCH.md) · [Reading protocol](READING.md) · [Research log](research/RESEARCH_LOG.md) · [Manuscript](research/paper/README.md) · [Source data and credits](DATA.md) · [Sheet-switch detection paper](PAPER.md)

## PHerc0139 winding correction

The proposed w046 cut removed **97.0% of coincident nodes** and preserved **97.5% of nodes farther than eight voxels** from w045. The largest projected union stayed near 38.36 cm². The marks were simulated from geometric distance. The physical join and any change in readable area require independent review. [Case, mesh hashes and reproduction](cases/pherc0139-w045-w046/README.md)

![Matched original and revised mesh intersections on three raw CT slices](cases/pherc0139-w045-w046/adjacent-axial-ct.png)

![Published central-depth CT with and without proposed w046 exclusions](cases/pherc0139-w045-w046/flattened-before-after.png)

## Local flattening across four scrolls

The sparse UV fit uses measured mesh-edge lengths. Compared with a uniform chart on the same four real patches, the 90th-percentile edge stretch fell from **17.7–30.2%** to **5.3–8.5%**. The held-out diagonal metric and 90th-percentile face area error also improved on every patch. There were zero flipped faces on 53,109 comparable triangles. [Exact measurements](figures/flattening.json) · [Python implementation](tools/flatten.py)

![Uniform and fitted UV distortion across four scrolls](figures/flattening.png)

![PHerc0139 fibers rendered through uniform and fitted UV charts at matching contrast](figures/aurelian-flat.png)

This separate PHerc0139 w041 texture control uses the same CT intensity and pixel scale in both charts. Edge and area error fell. The 90th-percentile diagonal error changed from 2.04% to 2.05%. [Crop coordinates](figures/aurelian-flat-source.json) · [Texture warp measurements](figures/aurelian-flat.json)

## Where the sheet detector works and fails

| Evidence | Result |
| --- | --- |
| Review simulation | 16,959 of 17,217 near cells retained and 2,002 of 6,096 far cells excluded on PHerc0139. One window retained only 41.4% of near cells. |
| Patch restart | Three of four historical stalls grew beyond 50 cells with a supported patch. A patch could also weaken a previously successful trace. |
| SwitchBench-natural v1 | Our CT plus geometry detector found 47 of 213 switches and 10 of 122 gradual switches at 0.158 false alarms per 100 mm; tuned peak selection raises this to 54 switches (14 gradual) at 0.225 on the original forest seed. Across seven seeds the same recipe gives 44–55 hits; a 7-seed ensemble scores 48 at 0.152 false alarms. OneSheet found 76 and sheet-guard CT found 65 at their respective operating points. |

| Gradual hit | Gradual miss |
| --- | --- |
| ![Saved gradual transition with an alarm near the reference](figures/gradual-hit.png) | ![Saved gradual transition without an alarm in tolerance](figures/gradual-miss.png) |

The panels show the first eligible hit and miss away from development geometry. Yellow marks the reference, and rose marks alarms. The Python replay includes all 213 counted events. [Complete benchmark, splits and baselines](switchbench/README.md)

The detector ships as a runnable CLI with fitted models: `python switchbench/predict.py MESH_DIR --model switchbench/model_geo.joblib --out alarms.json` needs only a tifxyz mesh, and the CT model additionally takes 17-tap profiles along each vertex normal. [Detector CLI and weights](switchbench/README.md#turnkey-detector)

## Ink3D-9um: new hybrid 3D-stem + 2D U-Net (December 31, 2026)

**Ink3D-9um** is a 6,320,130-parameter surface-volume ink detector trained from scratch on all 29 public `ink_9um` representations (10,697 complete 128×128 tiles from 26 representations across PHerc0139, PHerc1667, PHercParis4 and PHerc0814). It applies a local 3D stem with softmax attention over depth plus a max-over-depth branch to a 2D U-Net, with per-crop robust-MAD normalisation, 17-of-21 Z-window jitter, flips/rotations, intensity/polarity augmentation, and smoothed BCE + Dice loss.

| Final no-TTA evaluation (best valmask checkpoint, step 21,000) | Validation masks | Held-out whole windings |
|---|---:|---:|
| Pixel average precision | **0.7448** | **0.7967** |
| AUROC | **0.8602** | **0.8813** |
| Balanced accuracy | **0.7844** | **0.8047** |

Pooled over 8.89M evaluated pixels: **AP 0.7893 / AUROC 0.8909 / balanced accuracy 0.8172**. Complete validation masks (adding 22 background-only tiles): **AP 0.6799 / AUROC 0.8520**. Simple per-tile intensity/high-pass controls are near chance (AUROC 0.47–0.54). Training loss fell for all 6 h (0.84→0.68 total) while validation peaked around 45–60 min and then declined; the last checkpoint dropped to held-out AP 0.7653.

![Ink3D-9um training loss and validation progression](research/ink3d_9um/loss_and_metrics.png)

**Negative results are included.** On an unseen scroll, PHerc0841 w00 (six frozen crops, never in training), pooled AP was **0.1336 / AUROC 0.5777** (crop macro AP 0.1921 / AUROC 0.3815; three of six crops contained no ink), so out-of-the-box cross-scroll generalisation is not demonstrated. A TTA implementation bug was found and fixed; published numbers are **no-TTA**. No letters or text are claimed. [Model card, weights, full report, code and results](research/ink3d_9um/README.md) · [Run report](research/ink3d_9um/REPORT.md) · [Standalone inference CLI](research/ink3d_9um/code/ink3d_infer.py) · [Dataset coverage](research/ink3d_9um/dataset.md) · [Polarity audit](research/ink3d_9um/polarity_audit.png)

![Training-data polarity audit](research/ink3d_9um/polarity_audit.png)

## All prior ink and reading experiments

The 143,073-parameter **raw 3D InkNet** uses only each 96³ raw CT crop for prediction. After 8,544 GPU updates, it reached **0.190 crop-balanced AP** on PHerc1667 versus **0.230** for texture ExtraTrees. [Raw 3D model, checkpoint and frozen results](research/ink3d/README.md)

The separate **surface-conditioned model** improved crop-balanced AP over center-plane texture on PHerc0814 and PHerc1667 w031. On w031 it reached **0.080**, versus **0.031** for texture and **0.030** with depth reversed. Frozen follow-up tests on Paris4 w00 and w01 both favored raw center intensity. [Surface model, controls and results](research/surface/README.md)

![Matched CT, center texture, ordered depth, reversed depth and reviewed masks](research/surface/label-examples.png)

A compact **8,289-parameter context CNN**, reflection and nine-plane variants, expanded-cohort training, multiscale/contrast-invariant texture controls and prospective PHerc0841 tests are preserved in the [complete run archive](research/remote/runs) and summarized in the [experiments index](EXPERIMENTS.md). The strongest retrospective context model reached 0.366 mean crop-balanced AP on examined PHerc1667 windings, but the prespecified PHerc0841 prospective test was negative (context 0.0838 vs texture 0.1037) and reading trials returned no verified text.

The reading ledger records image bounds, human-supported signs, uncertain readings and editorial alternatives. **No verified new text is claimed anywhere in this repository.** [Papyrology and transcription workflow](READING.md) · [Research manuscript](research/paper/README.md)

## Complete research archive

Everything completed in this project is indexed in **[EXPERIMENTS.md](EXPERIMENTS.md)**: every model, benchmark, run record, negative result, figure and code snapshot.

- `research/ink3d_9um/` — Ink3D-9um model, two checkpoints, training/eval/inference/data-staging code, metrics, report, loss/polarity figures, dataset audit, PHerc0841 negative test and 3D-prize volume audit.
- `research/ink3d/` and `research/surface/` — earlier raw 3D InkNet and surface-conditioned depth models, checkpoints and frozen results.
- `research/remote/` — all 23 run records (READMEs, results, checkpoints, tables and figures) plus experiment scripts and protocol notes; relative links preserved.
- `research/paper/` — seven-page research manuscript in Markdown and PDF, with figures and build script.
- `research/validation/` — validation figures and diagnostics.
- `research/scripts_archive/` — earlier exploration scripts.
- `research/RESEARCH_LOG.md` — chronological research log including failures, corrections and negative findings.
- `research/OPEN_PROBLEMS_REVIEW.md`, `research/LEAD1218_REVIEW.md`, `research/reading-ledger.csv` — open-problem notes, unverified-lead review and reading ledger.
- `research/ink3d_9um/3D_PRIZE_GROUNDWORK.md` — audit of the 13 eligible 3D Ink Detection Prize volumes and public baseline; no raw-CT crop-only model was trained or validated.

## Run the offline checks

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
python tools/verify.py
python switchbench/replay.py --kind gradual --outcome miss --out gradual.png
python tools/viewer.py tools/stress/0306B_f0.npz tools/example_stack render 0 review.png --votes tools/example_marks.csv
```

[Inspection and tifxyz export](GUIDE.md) · [Earlier illustrated mesh study](PapyrusDrift.pdf)
