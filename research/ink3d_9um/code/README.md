# Ink3D-9um code snapshot

1. `fetch_labels5.py` — fetch all 61 public `ink_9um` label/mask zarrs (29 representations) from `hf://buckets/scrollprize/datasets`, build dense annotation-plane masks and per-tile stats.
2. `stage_v2.py` / `stage_val_extra.py` — select tiles and stream public S3 surface chunks: aligned 2.4 um L2 z 13:97 mean-pooled ×4 → 21 slices; native 9.362 um L0 planes 4:25 → 21 slices; cache uint8 `[n,21,128,128]`. Held-out windings: pherc0139-w043, pherc1667-w031, phercparis4-w09. Validation-mask segments: pherc0139-w016, pherc0814-46527, pherc1667-w029.
3. `train_v2.py` — model, augmentations, masked loss, wall-clock cosine schedule, validation every 3,000 steps, best-valmask checkpoint, history logging. Final run: `--seconds 21600 --batch-size 32 --optimizer adamw --lr 1e-3 --weight-decay 1e-4 --warmup-steps 1000 --min-lr-frac 0.02 --eval-every 3000 --log-every 100 --workers 8 --seed 42`.
4. `final_eval.py` / `final_eval_full.py` — no-TTA/TTA evaluation (TTA applies inverse flips), pixel AP/AUROC/balanced accuracy, per-tile intensity baselines, samples, complete validation-mask tiles.
5. `ensemble_eval.py` — valmask-only selection among checkpoint averages, then final evaluation.
6. `eval_ph0841.py` — streamed cross-scroll test on unseen PHerc0841 w00 frozen crops.
7. `ink3d_infer.py` — standalone inference CLI (single cube, tile list, or rectangular tile range from public S3 segments), with inverse-flip TTA.
8. `summarize_history.py`, `plot_results.py`, `make_report_retry.py` — progression summary, plotting and report assembly.

`stage_cfg.json` holds download workers; `sources_full.json` holds public S3 surface metadata; `label_entries.json.gz` holds the cached nonempty label chunk index.
