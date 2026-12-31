# Cross-scroll ink transfer to PHerc1667

The compact detector did not meet the held-out evidence gate. Keep the result as a research record.

The 143,073-parameter model completed 8,544 of 8,544 updates on CPU. Paris4 contributed 1,068 training crops and PHerc0139 contributed 57. The optimizer alternated between acquisitions and checkpoint selection used acquisition-balanced validation loss. The 16 held-out PHerc1667 crops came from windings w029 and w031 and contained 1,663 labeled ink sites and 6,070 labeled blanks. The evaluator froze score thresholds on validation data from the two training acquisitions before scoring the withheld scroll.

| Method | Point AP | Crop-balanced AP | Recall | False positive rate |
| --- | ---: | ---: | ---: | ---: |
| Two-scroll InkNet | 0.170 | 0.163 | 0.202 | 0.352 |
| Paris4-only InkNet | 0.207 | 0.196 | 0.340 | 0.366 |
| Raw intensity | 0.233 | 0.227 | 0.453 | 0.416 |
| Texture logistic regression | 0.231 | 0.221 | 0.703 | 0.703 |
| Texture ExtraTrees | 0.238 | 0.230 | 0.720 | 0.694 |

Crop-balanced AP changed by -0.067 against the strongest pooled control, Texture ExtraTrees, with a paired crop-resampling interval of [-0.149, -0.005]. The resampling preserved winding membership. Both windings contain correlated sites, and a two-winding sample from one scroll gives limited evidence about other scrolls. This experiment measures voxel-level transfer. It does not establish readable letters or challenge eligibility.

[Protocol and reproduction](../../MULTISCROLL.md) · [Data and registration preflight](../2026-12-29-mixed-preflight/README.md)
