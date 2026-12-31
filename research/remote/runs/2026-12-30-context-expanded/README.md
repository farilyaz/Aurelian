# Private expanded-data experiment

Training the compact context model on 115 crops produced lower PHerc1667 performance than the previous 43-crop model. The expanded CNN reached mean crop-balanced AP 0.236 on four primary windings. Texture trained on the exact same expanded cohort reached 0.201. The strongest earlier context checkpoint remains at 0.366 on these examined regions.

## Data and model controls

Preparation collected 96 Paris4 crops, 24 from each of the same four training windings, using 171,535,875 transferred bytes. Combined with the existing 19 PHerc0139 crops, this supplied 115 unique training coordinates. The original 43 training crops are an exact subset by segment, coordinates and CT digest. All ten validation crops remained identical. The architecture, seed 6119, source balancing, augmentation and 640-step schedule were retained. Validation selected step 80 with AP 0.1945.

The original texture comparator in the CNN's `result.json` was fitted on the original 43-crop cohort. We additionally refit the unchanged texture procedure on exactly the expanded CNN cohort and verified equality of training coordinates and CT digests before scoring. The refitted model and its provenance are under `texture/`.

| PHerc1667 winding | Expanded CNN | Expanded texture | Earlier context CNN |
| --- | ---: | ---: | ---: |
| w013 | 0.111 | 0.068 | 0.097 |
| w018 | 0.260 | 0.303 | 0.288 |
| w023 | 0.193 | 0.085 | 0.599 |
| w028 | 0.378 | 0.346 | 0.479 |
| Primary mean | 0.236 | 0.201 | 0.366 |
| w029 | 0.023 | 0.022 | 0.017 |
| w031 | 0.027 | 0.033 | 0.031 |
| Repeat mean | 0.025 | 0.028 | 0.024 |

More crops under this sampling and training schedule did not yield a better replacement. This experiment does not isolate data quality, optimization or acquisition effects. No test labels entered optimization or checkpoint selection. These were previously examined test regions, and the repeated regions remain difficult.

[Complete training manifest](training-manifest.json) · [Selection history and checkpoint digest](frozen.json) · [CNN evaluation](result.json) · [Expanded texture evaluation](texture/result.json) · [CNN weights](reflect.pt) · [Texture weights](texture/texture.joblib)

Raw CT stayed on the existing remote CPU host. Only manifests, model weights and evaluation results were collected locally. The public release was not changed.
