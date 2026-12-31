# Cross-scroll ink transfer to PHerc1667

The compact detector did not meet the held-out evidence gate. Keep the result as a research record.

The 143,073-parameter model completed 8,544 of 8,544 updates on CUDA. Paris4 contributed 1,068 training crops and PHerc0139 contributed 57. The optimizer alternated between acquisitions and checkpoint selection used acquisition-balanced validation loss. The 16 held-out PHerc1667 crops came from windings w029 and w031 and contained 1,663 labeled ink sites and 6,070 labeled blanks. The evaluator froze score thresholds on validation data from the two training acquisitions before scoring the withheld scroll.

| Method | Point AP | Crop-balanced AP | Recall | False positive rate |
| --- | ---: | ---: | ---: | ---: |
| Two-scroll InkNet | 0.195 | 0.190 | 0.286 | 0.384 |
| Paris4-only InkNet | 0.207 | 0.196 | 0.340 | 0.366 |
| Raw intensity | 0.233 | 0.227 | 0.453 | 0.416 |
| Texture logistic regression | 0.231 | 0.221 | 0.703 | 0.703 |
| Texture ExtraTrees | 0.238 | 0.230 | 0.720 | 0.694 |

Crop-balanced AP changed by -0.040 against the strongest pooled control, Texture ExtraTrees, with a paired crop-resampling interval of [-0.082, +0.061]. The resampling preserved winding membership. Both windings contain correlated sites, and a two-winding sample from one scroll gives limited evidence about other scrolls. This experiment measures voxel-level transfer. It does not establish readable letters or challenge eligibility.

This GPU run replicates the fixed CPU protocol on the same data. PHerc1667 was excluded from all fitting. Its CPU-run scores were already known, so this replication does not provide a new independent test scroll. [CPU comparison](../2026-12-29-mixed-result/README.md)

[Protocol and reproduction](../../MULTISCROLL.md) · [Data and registration preflight](../2026-12-29-mixed-preflight/README.md)
