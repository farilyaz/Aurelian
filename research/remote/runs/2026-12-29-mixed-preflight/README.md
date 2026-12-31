# Two-scroll ink experiment preflight

The 143,073-parameter center-only model uses PHercParis4 and PHerc0139 for training, with PHerc1667 withheld. The crop ledgers and registration reports are stored here. Raw CT stayed on the remote host.

| Scroll and split | Crops | Ink voxels | Blank voxels |
| --- | ---: | ---: | ---: |
| PHercParis4 train | 1,068 | 1,256 | 3,969 |
| PHerc0139 train, w035/w039/w040 | 57 | 13,829 | 35,408 |
| PHercParis4 validation | 341 | 367 | 983 |
| PHerc0139 validation, w041 | 8 | 1,406 | 6,650 |
| PHerc1667 external test, w029 | 8 | 170 | 3,551 |
| PHerc1667 external test, w031 | 8 | 1,493 | 2,519 |

The PHercParis4 test split has another 438 diagnostic crops. The reconstructed 1,847-crop Paris4 manifest matched the prior run byte for byte and passed the offline integrity audit. Dense native masks contribute more labeled voxels per crop. These voxel counts should be read with the crop and winding counts because nearby labels are correlated. The four-update smoke run sampled each training acquisition twice and produced a finite validation loss.

The real run uses 8,544 center-only updates with alternating acquisitions and validation loss averaged across acquisitions. Low-priority CPU training started on the existing remote host to avoid a new rental. Its 155-minute cutoff prevents a partial run from proceeding to the external evaluator. The external scorer freezes operating thresholds on the training-source validation sets. It compares the final checkpoint with the original Paris4-only checkpoint, raw intensity, texture logistic regression and texture ExtraTrees. It reports both point and crop-balanced average precision, operating-point recall and false-positive rate, and paired intervals that resample crops within windings.

The mixed checkpoint and the PHerc1667 comparison are pending. This test measures transfer for labeled voxels from a single withheld scroll. A positive result would still need flattened readability evidence before it could support a decipherment claim. [Experiment protocol](../../MULTISCROLL.md)
