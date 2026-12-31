# Aurelian private surface ink transfer trial

This experiment holds out all Paris4 data from training. It compares the released PHerc0139-only depth classifier against a depth-order-invariant model trained on 19 PHerc0139 tiles and 10 PHerc1667 tiles. The candidate uses symmetric pairs around the center plane, local contrast at two scales, and equal summed weights for each training acquisition and class. A matched PHerc0139-only invariant model measures the effect of adding PHerc1667. The two former PHerc1667 test windings serve as training inputs here, so this run makes no held-out claim for them. The older PHerc0814 result remains a repeated diagnostic.

| Held-out winding | Center intensity | Center texture | Released ordered depth | Invariant PHerc0139 only | Invariant two sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paris4 w02 | 0.151 | 0.145 | 0.184 | 0.158 | **0.201** |
| Paris4 w03 | 0.240 | **0.275** | 0.221 | 0.254 | 0.230 |
| Paris4 w05 | 0.185 | **0.451** | 0.245 | 0.267 | 0.163 |
| PHerc0814 repeated diagnostic | 0.084 | 0.084 | **0.102** | 0.086 | 0.085 |

Values are crop-balanced average precision on five reviewed tiles per winding. The two-source candidate gained 0.017 over the best released control on w02 and trailed simpler controls on w03 and w05. The mean across the three Paris4 windings was 0.198 versus 0.290 for center texture and 0.217 for released ordered depth. This provides no reason to replace the released model. The five tiles within each winding cover a small local sample of correlated pixels.

The two models, per-region metrics and training manifest are private. Verify them with `shasum -a 256 -c SHA256SUMS`. The [trial script](../../ink_multisource.py) tested reversal invariance on generated input and froze the training cohort before scoring the external windings. Training and evaluation used spare CPU on the existing remote host and added no new GPU rental.
