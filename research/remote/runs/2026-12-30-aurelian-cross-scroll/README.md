# Private PHerc1667 surface ink transfer

PHerc1667 was excluded from fitting and checkpoint selection. The model pair trained on 19 PHerc0139 and 24 Paris4 tiles, with 10 validation tiles from PHerc0139 w041 and PHerc0814 46527. Each arm ran 640 CPU updates. Validation selected update 80 for the center-plane model and update 160 for the depth model. The matched texture classifier used the same training tiles. The test covers 24 reviewed tiles across four PHerc1667 windings that were unused by the earlier local surface experiments.

| Held-out winding | Center intensity | Released texture | Released depth | Matched texture | Center CNN | Depth CNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w013 | 0.087 | 0.075 | **0.089** | 0.080 | 0.077 | 0.082 |
| w018 | 0.321 | **0.364** | 0.352 | 0.268 | 0.323 | 0.323 |
| w023 | 0.139 | 0.067 | 0.072 | 0.080 | **0.273** | 0.066 |
| w028 | 0.384 | 0.349 | 0.374 | 0.359 | **0.416** | 0.345 |
| Equal-winding mean | 0.233 | 0.214 | 0.222 | 0.197 | **0.272** | 0.204 |

Values are crop-balanced average precision. The depth arm missed its release gate. The center-plane comparator was the strongest overall and beat matched texture in three of the four windings. It still trailed released texture on w018. This is a result for labeled pixels of published aligned surfaces. It does not establish a raw 3D ink result or readable text.

## Center-plane follow-up

The same frozen center CNN had an equal-winding mean gain of +0.075 against matched texture and +0.059 against released texture on the four fresh windings. The paired bootstrap intervals were +0.016 to +0.136 and +0.004 to +0.114, respectively. This audit followed inspection of the primary report, which makes it exploratory for promoting the center model.

On the two earlier PHerc1667 cohorts, scored here as a separate replication, the center CNN averaged 0.027 against 0.038 for matched texture. The paired interval for the difference was −0.030 to −0.005. The gain did not replicate on those lower-ink cohorts, which have approximately 2.1% and 6.6% labeled positive pixels. This rules out a release update based on the present evidence. Bootstrap calculations resampled whole tiles within each winding and excluded draws that lost a labeled class. [Audit and repeat crop manifests](center-audit.json)

The first score attempt failed loading the texture model. The retry corrected the loader and reused the frozen weights. The protocol, checkpoints, exact coordinates and all control scores are preserved. [Protocol](../../CROSS_SCROLL_INK.md) · [Frozen training and checkpoint hashes](frozen.json) · [Full per-winding results](result.json)
