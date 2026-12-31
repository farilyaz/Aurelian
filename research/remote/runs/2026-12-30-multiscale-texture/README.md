# Private multiscale texture experiment

Two ExtraTrees controls tested whether broader spatial texture and contrast invariance reduce transfer failures. They use the same 43-crop training cohort and per-crop sampled training sites as the original texture procedure. No evaluated target labels entered fitting. The feature choices were motivated by earlier target failures, making the experiment exploratory.

The signed model has 17 channels, and the invariant model has 12. At Gaussian scales 1.3, 3, 6 and 12, both use residual structure, local standard deviation and gradient magnitude. The signed version additionally retains smoothed intensity and raw normalized intensity. The invariant version uses absolute residuals and omits sign-dependent intensities.

Each tree ensemble uses 64 estimators, minimum leaf size 10, class balancing and seed 211. Each crop supplies up to 1,400 reviewed sites, selected identically for the two new arms. The saved original texture model supplies the four-feature comparator. The models and validation results were saved before evaluating target crops.

| Region | Original texture | Signed multiscale | Invariant multiscale |
| --- | ---: | ---: | ---: |
| PHerc1667 w013 | 0.080 | 0.116 | 0.192 |
| PHerc1667 w018 | 0.268 | 0.237 | 0.254 |
| PHerc1667 w023 | 0.080 | 0.070 | 0.069 |
| PHerc1667 w028 | 0.359 | 0.348 | 0.341 |
| Primary mean | 0.197 | 0.193 | 0.214 |
| PHerc1667 w029 | 0.044 | 0.037 | 0.018 |
| PHerc1667 w031 | 0.032 | 0.026 | 0.032 |
| Repeat mean | 0.038 | 0.032 | 0.025 |
| PHerc0841 pilot | 0.322 | 0.324 | 0.210 |

Entries are crop-balanced AP. The invariant model's primary mean improves modestly, driven by w013, while repeat and PHerc0841 performance decline. The signed PHerc0841 change is small and comes from a three-crop pilot with only one mixed-class crop. These results do not support replacing the strongest earlier context model or claiming a general transfer improvement.

The invariant feature arrays were exactly unchanged by CT contrast reversal across every evaluated crop, with maximum absolute feature error 0. This validates the intended representation while showing that invariance alone does not solve the detection problem.

[Frozen training provenance and bundle digest](frozen.json) · [Validation scores](validation.json) · [Full target and per-crop results](result.json) · [Model bundle](models.joblib)

The PHerc0841 alignment and label limitations from the source investigation remain applicable. No optical reading or translation was established. Training and evaluation used cached data on the existing CPU host.
