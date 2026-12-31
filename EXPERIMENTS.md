# Experiments, models, findings and code index

This public archive retains the complete research trail: every completed model, benchmark, run record, negative result, figure and code snapshot, including the December 2026 progress-prize work and the Ink3D-9um retry.

**No new readable text, letters, sentences or columns are claimed.** Reading trials returned no verified text; all localization metrics are pixel/tile scores, not decipherment.

## Core releases and completed models

| Track / model | Status and key finding | Artifacts |
|---|---|---|
| **Ink3D-9um hybrid 3D-stem + 2D U-Net** (new Dec 31 2026) | 6.32M-param surface-volume ink detector trained from scratch on 29 public `ink_9um` representations. Best valmask checkpoint (step 21k, no TTA): valmask macro AP 0.7448/AUROC 0.8602, held-out windings AP 0.7967/AUROC 0.8813, pooled 8.89M px AP 0.7893/AUROC 0.8909; full valmask AP 0.6799. Last checkpoint AP lower (overfitting after ~1h). Unseen PHerc0841 cross-scroll test negative/weak (AUROC 0.5777). TTA bug corrected; published metrics no-TTA. No letters read. | [README](research/ink3d_9um/README.md), [report](research/ink3d_9um/REPORT.md), [weights](research/ink3d_9um/checkpoints), [code](research/ink3d_9um/code), [loss graph](research/ink3d_9um/loss_and_metrics.png), [cross-scroll result](research/ink3d_9um/metrics/ph0841_cross_scroll.json) |
| **Aurelian winding/tifxyz workflow** | Reviewer-guided correction, coordinate-preserving tifxyz export, mesh restart, duplicate-winding case, local UV flattening across four scrolls, offline CT viewer. Simulated votes; human reading/time unverified. | [README](README.md), [case](cases/pherc0139-w045-w046/README.md), [flattening](figures/flattening.json), [guide](GUIDE.md), [results](RESULTS.md) |
| **SwitchBench sheet-switch detector** | CT+geometry ExtraTrees: 47/213 @0.158 FA/100mm; tuned peaks 54/213 (14 gradual) @0.225; 7-seed ensemble 48 @0.152; HGB union 63 @0.299 exploratory. Benchmark overlaps development; no editor study. | [README](switchbench/README.md), [summary](switchbench/summary.json), [paper](PAPER.md), [models+CLI](switchbench/predict.py), [replay](switchbench/replay.py) |
| **Raw 3D InkNet (96³ CT)** | 143k-param raw 3D model; Paris4 pilot and two-scroll replication; 0.190 crop-balanced AP on PHerc1667 vs 0.230 texture; negative transfer overall; checkpoint released. | [README](research/ink3d/README.md), [checkpoint](research/ink3d/best.pt), [results](research/ink3d/result.json) |
| **Surface-conditioned depth CNN** | PHerc0139-only model; best on PHerc0814 and PHerc1667-w031 (0.080 vs 0.031 texture); Paris4 follow-ups favored center intensity; negative/mixed transfer. | [README](research/surface/README.md), [weights](research/surface/models.joblib), [results](research/surface/result.json), [figure](research/surface/label-examples.png) |
| **Compact context/reflection/multiscale/texture experiments** | 8,289-param context CNN 0.366 retrospective on examined PHerc1667 windings vs 0.197 texture; expanded cohort 0.236; reflected 0.293; nine-plane context 0.187; multiscale/contrast-invariant texture did not replace baseline; prospective PHerc0841 control context 0.0838 vs texture 0.1037 (negative). | [remote run records](research/remote/runs), [paper](research/paper/README.md) |
| **Reading audits and PHerc1218 lead review** | Optical/OCR and context-model reading trials returned no verified text; PHerc1218 geometric lead failed confirmation; PHerc0841 projection relationship verified exactly; no new letters claimed. | [READING.md](READING.md), [ledger](research/reading-ledger.csv), [review](research/LEAD1218_REVIEW.md), [run records](research/remote/runs) |
| **3D Ink Detection Prize groundwork** | Audited 13 eligible first-listed volumes and downloaded/verified public 3D baseline; no raw-CT crop-only model trained or evaluated; not a 3D-prize entry. | [notes](research/ink3d_9um/3D_PRIZE_GROUNDWORK.md), [volume audit](research/ink3d_9um/3d_prize_volumes.json) |

## Complete run archive (`research/remote/runs/`)

Each directory preserves the README, result JSONs, checkpoints, tables and figures for that experiment. Negative results are retained rather than removed.

| Run | Subject | Record |
|---|---|---|
| `2026-12-29-a5000` | Paris4 compact ink pilot | [README](research/remote/runs/2026-12-29-a5000/README.md) |
| `2026-12-29-mixed-preflight` | Two-scroll ink experiment preflight | [README](research/remote/runs/2026-12-29-mixed-preflight/README.md) |
| `2026-12-29-mixed-result` | Cross-scroll ink transfer to PHerc1667 | [README](research/remote/runs/2026-12-29-mixed-result/README.md) |
| `2026-12-29-texture-0139` | PHerc0139 w041 texture transfer; raw/texture below prevalence (negative) | [results](research/remote/runs/2026-12-29-texture-0139/out/results.json) |
| `2026-12-30-841-projection-check` | PHerc0841 render-consistency check | [README](research/remote/runs/2026-12-30-841-projection-check/README.md) |
| `2026-12-30-841-projection-input` | Fixed-model projection-input comparison | [README](research/remote/runs/2026-12-30-841-projection-input/README.md) |
| `2026-12-30-841-prospective` | Prospective PHerc0841 spatial follow-up | [README](research/remote/runs/2026-12-30-841-prospective/README.md) |
| `2026-12-30-aurelian-cross-scroll` | Private PHerc1667 surface ink transfer | [README](research/remote/runs/2026-12-30-aurelian-cross-scroll/README.md) |
| `2026-12-30-aurelian-multisource` | Aurelian private surface ink transfer trial | [README](research/remote/runs/2026-12-30-aurelian-multisource/README.md) |
| `2026-12-30-aurelian-rank-blend` | Aurelian private rank calibration and orientation control | [README](research/remote/runs/2026-12-30-aurelian-rank-blend/README.md) |
| `2026-12-30-aurelian-reading-panel` | Private PHerc1667 detection and reading audit | [README](research/remote/runs/2026-12-30-aurelian-reading-panel/README.md) |
| `2026-12-30-context-expanded` | Private expanded-data experiment | [README](research/remote/runs/2026-12-30-context-expanded/README.md) |
| `2026-12-30-context-long` | Private longer-training check | [README](research/remote/runs/2026-12-30-context-long/README.md) |
| `2026-12-30-context-trained` | Private compact context model | [README](research/remote/runs/2026-12-30-context-trained/README.md) |
| `2026-12-30-context-w023-reading` | Private context-model reading trial | [README](research/remote/runs/2026-12-30-context-w023-reading/README.md) |
| `2026-12-30-contrast-audit` | Private contrast-sensitivity diagnostic | [README](research/remote/runs/2026-12-30-contrast-audit/README.md) |
| `2026-12-30-depth-context` | Private nine-plane context model | [README](research/remote/runs/2026-12-30-depth-context/README.md) |
| `2026-12-30-gpu-replication` | Cross-scroll ink transfer to PHerc1667 | [README](research/remote/runs/2026-12-30-gpu-replication/README.md) |
| `2026-12-30-independent-sources` | Private independent-source investigation | [README](research/remote/runs/2026-12-30-independent-sources/README.md) |
| `2026-12-30-multiscale-texture` | Private multiscale texture experiment | [README](research/remote/runs/2026-12-30-multiscale-texture/README.md) |
| `2026-12-30-reflect-trained` | Private reflected-context training experiment | [README](research/remote/runs/2026-12-30-reflect-trained/README.md) |
| `2026-12-31-ink3d` | First Ink3D run (artifacts lost before download; superseded by retry) | [report](research/remote/runs/2026-12-31-ink3d/REPORT.md) |
| `2026-12-31-ink3d-retry` | Final 6 h Ink3D-9um retry: metrics, history, checkpoints, PHerc0841 negative test, autoclose record | [report](research/remote/runs/2026-12-31-ink3d-retry/REPORT.md) |

## Other archived material

- `research/remote/` — experiment code, helpers, protocol documents and the full run archive (relative links preserved).
- `research/paper/` — seven-page research manuscript (`manuscript.md`), formatted PDF, figures and build script.
- `research/validation/` — validation figures and diagnostic images from the research programme.
- `research/scripts_archive/` — earlier research scripts (interesting/negative exploration archive; not all are standalone).
- `research/RESEARCH_LOG.md` — chronological research log with findings, corrections and negative results.
- `research/OPEN_PROBLEMS_REVIEW.md` — open-problem review notes from Dec 28 2026.
- `research/reading-ledger.csv` — image-linked reading ledger (no verified new text).

## Dataset and licence

Code is MIT. Scan-derived data, images, tables, meshes, figures and experimental model weights are distributed under CC BY-NC 4.0 with Vesuvius Challenge attribution; see [DATA.md](DATA.md). No endorsement by the organisers is implied.

