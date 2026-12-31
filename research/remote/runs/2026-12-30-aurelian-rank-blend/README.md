# Aurelian private rank calibration and orientation control

The released PHerc0139-only surface detector was kept fixed. A three-term blend ranked center intensity, center texture, and the average of the two depth orientations within each tile. A coarse simplex search used only PHerc0139 w041 and PHerc1667 w029/w031. It selected a weight of 1.0 on the depth-orientation average and 0.0 on the other terms. The weights were frozen before testing Paris4 w06, w07 and w09, which the prior two-source trial had not scored.

| Held-out winding | Center intensity | Center texture | Ordered depth | Depth consensus | Equal-rank blend | Calibrated blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris4 w06 | **0.165** | 0.140 | 0.132 | 0.134 | 0.144 | 0.144 |
| Paris4 w07 | **0.293** | 0.276 | 0.220 | 0.240 | 0.258 | 0.236 |
| Paris4 w09 | 0.361 | **0.393** | 0.342 | 0.378 | 0.359 | 0.359 |
| Mean | 0.273 | 0.270 | 0.231 | 0.251 | 0.254 | 0.246 |

All values are crop-balanced average precision over five reviewed tiles per winding. Uncalibrated averaging of the two orientations improved on ordered depth in all three windings. The simple intensity or texture baseline still led each winding. The calibrated blend was weaker than the uncalibrated depth average in the mean. Leave the public method at its reviewed snapshot. The run tests a surface-conditioned model and offers no raw 3D or reading claim.

[Code](../../ink_rank_blend.py) · [Frozen calibration and input hashes](frozen.json) · [Complete metrics and crop locations](result.json)
