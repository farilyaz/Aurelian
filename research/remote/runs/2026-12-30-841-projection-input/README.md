# Fixed-model projection-input comparison

The verified supplied depth maximum was substituted for the native center-plane image while retaining the same detectors, labels and crop weights. This post-hoc comparison uses the three earlier PHerc0841 pilot crops and six spatial-follow-up crops. It modifies neither the original prospective test report nor its prespecified result.

The supplied native projection is averaged laterally in 4 × 4 blocks to the same 128 × 128 input grid. Projection values are read directly from `w00_max_22_42.zarr/0/` at depth index 32. The prior check established equality with native CT[22:42] maximum at three sampled locations. The center-trained models are applied unchanged to both representations, which also changes their input distribution.

## Crop-balanced AP

| Cohort | Context, center | Context, projection | Texture, center | Texture, projection | Uniform |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier three-crop pilot | 0.123 | 0.308 | 0.322 | 0.189 | 0.208 |
| Six-crop spatial follow-up | 0.084 | 0.117 | 0.104 | 0.145 | 0.106 |

The context model's pooled improvement is large on the earlier pilot but does not imply better local discrimination. On its sole mixed-class crop, context AP decreases from 0.535 to 0.526, below uniform AP 0.624. Texture improves from 0.639 to 0.666 on that crop while its pooled score declines.

Across the three mixed-class crops in the six-crop follow-up, mean individual-crop AP changes from 0.252 to 0.258 for context and 0.237 to 0.242 for texture. The uniform-score mean is 0.212. Thus the broader pooled change includes substantial effects from ordering between crops. No significance or reading claim follows from these small samples.

All saved center-input context predictions were reproduced within 1e-7 before evaluation. Model hashes, original tile hashes and new projection hashes are recorded. The run read 1,727,581 bytes under its 32 MiB cap and used the existing remote CPU host. Raw projection data remain remote.

The input choice was proposed after examining the prior failures and projection check. The follow-up locations were already scored before this representation experiment. This experiment therefore provides exploratory evidence about input conventions, and its scores remain separate from the original prospective result. No model was refitted, no threshold was tuned and no public release was changed.

[Per-cohort and per-crop results, source URLs and hashes](report.json)
