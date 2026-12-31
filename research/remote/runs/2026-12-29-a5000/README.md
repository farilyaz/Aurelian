# Paris4 compact ink pilot

On December 29, 2026, one Runpod RTX A5000 trained the 143,073-parameter InkNet on 1,068 PHercParis4 training crops at 9.6 µm, with 1,256 ink and 3,969 blank sites. Validation used 341 crops and testing used 438 crops in separate spatial regions. The two trials each completed 8,544 updates. The center-only trial took 123 seconds and the rotation trial 127 seconds. The majority of paid time was CT staging.

| Method | Validation AP / crop-balanced AP | Test AP / crop-balanced AP |
|---|---:|---:|
| Center-only InkNet | 0.375 / 0.573 | 0.573 / 0.541 |
| Rotation InkNet | 0.361 / 0.474 | 0.537 / 0.522 |
| Local texture logistic regression | 0.495 / 0.539 | 0.702 / 0.596 |
| Local texture ExtraTrees | 0.520 / 0.563 | 0.657 / 0.590 |
| Raw intensity | 0.233 / 0.419 | 0.537 / 0.545 |

Crop-balanced validation AP selected center-only. On the held-out split its frozen threshold gave 48.1% recall and 37.9% false positive rate. The improvement over the strongest validation control on crop-balanced AP did not transfer to the holdout. Point scores provide no readability result. PHerc0139 w041 registration passed with median profile correlation 0.996 across 200 verification sites. Preparation was stopped when held-out scores did not support testing the checkpoint there. No cross-scroll scores were produced.

The compute pod xuzctggc36y47m ran for about 33 minutes before reaching EXITED. The estimated live charge was $0.09 including disk. Final metered billing had yet to post. Its 20 GB retained volume disk bills at the stopped rate until removed. This directory contains private results, coordinates and checkpoints only. CT payloads stayed on the pod. File digests were verified against the validation lock.
