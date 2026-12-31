# Ink3D code snapshot (2026-12-30/31)

Order of operations on the RunPod A4000 pod:

1. `fetch_labels5.py` — download all 61 public `ink_9um` label/mask zarrs (29 representations) via `hf sync --apply` filtered plans; build dense 2D label/mask planes at annotation z (aligned plane 10, native plane 14) and per-tile stats under `/workspace/ink3d/labels/`.
2. `stage_v2.py` — select tiles and download surface chunks from public S3 (`sources_full.json`), pool aligned level-2 z 13:97 ×4 mean → 21 slices, native L0 planes 4:25 → 21 slices; store uint8 memmaps `[n,21,128,128]` under `/workspace/ink3d/cache_v2/` plus `manifest.json`. Tiles: 10,697 train (26 reps), held-out windings `pherc0139-w043`/`pherc1667-w031`/`phercparis4-w09` (766 tiles), validation-mask segments `pherc0139-w016`/`pherc0814-46527`/`pherc1667-w029` (60 tiles), plus 22 extra background-only tiles (`stage_val_extra.py`-equivalent, staged separately) for complete validation masks.
3. `train_v2.py` — hybrid 3D stem (Conv3d×2 + InstanceNorm3d + LeakyReLU, softmax attention + max depth fusion → 32 channels) + 2D U-Net (32/64/128/256, bottleneck 384, GroupNorm+SiLU), 6,320,130 params. Random 17-of-21 z window, flips/rot90, gain/bias/per-plane z scale/noise, 10% polarity inversion, robust-MAD per crop, masked smoothed BCE (0.5) + 0.25 Dice. Run used `--seconds 21600 --batch-size 32 --optimizer adamw --lr 1e-3 --weight-decay 1e-4 --warmup-steps 1000 --min-lr-frac 0.02 --eval-every 3000 --log-every 100 --workers 8 --seed 42`.
4. `final_eval.py` / `final_eval_full.py` — final evaluation with optional 4-flip TTA, pixel AP/AUROC/balanced accuracy, per-tile z-scored intensity/high-pass baselines, sample PNG panels; full validation-mask evaluation includes the 22 extra background-only tiles.
5. `ensemble_eval.py` — valmask-only selection among checkpoint ensembles (best/last/step-30000/60000/90000/120000 if present) then TTA evaluation of the chosen ensemble on all groups and full validation masks.
6. `ink3d_infer.py` — standalone inference CLI for single cached cubes, tile lists, or rectangular tile ranges from public S3 segments. Outputs float16 probability map `.npy`, exists mask, `.json` summary, optional PNG.
7. `summarize_history.py`, `plot_results.py`, `make_report.py` — progression/plot/report assembly.

Notes:
- `fetch_labels5.py` uses `hf` CLI bucket sync plans; earlier direct HF REST requests hit resolver rate limits (HTTP 429).
- Labels are the official public `ink_9um` supervision/ink masks; no new labels were created.
- `sources_full.json` holds public S3 surface metadata (path, shape, chunks, compressor, native flag, separator, validation mask flag).
- `survey_local.json` holds per-representation coverage stats used to make `../dataset.md`.
- The checkpoint files `best_valmask.pt` (25 MB) and `last.pt` (25 MB) are saved under `../runs/final_adamw_6h/` when downloaded.
