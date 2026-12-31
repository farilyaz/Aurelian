# Private contrast-sensitivity diagnostic

The frozen context model reverses its score ordering on some examined regions. Inverting CT improves pooled scores on PHerc0841 and PHerc1667 w013, while harming w023 and w028. The PHerc0841 improvement largely reflects ordering between crops and does not demonstrate local ink recognition.

No weights, thresholds or source selection were fitted here. The audit used the same 24 PHerc1667 crops and three PHerc0841 supervision-mask crops already evaluated. Predictions on the saved PHerc0841 inputs were reproduced within absolute tolerance 1e-7 before scoring. Checkpoint and pilot-file digests are recorded.

## Pooled crop-balanced AP

| Examined region | Original input | Inverted CT | Complement of original score | Shuffled CT | Raw intensity |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc1667 w013 | 0.097 | 0.477 | 0.488 | 0.075 | 0.087 |
| PHerc1667 w018 | 0.288 | 0.262 | 0.266 | 0.208 | 0.321 |
| PHerc1667 w023 | 0.599 | 0.056 | 0.056 | 0.402 | 0.139 |
| PHerc1667 w028 | 0.479 | 0.245 | 0.246 | 0.348 | 0.384 |
| PHerc0841 pilot | 0.123 | 0.469 | 0.480 | 0.119 | 0.150 |

Image inversion applies 255 minus CT intensity before the unchanged normalization and network. Score complementation applies 1 minus predicted probability. The shuffle preserves each crop's intensity distribution and applies the same spatial permutation to all planes. The PHerc0841 inverse-intensity baseline reached 0.357 AP. These transformations were investigated after observing failures, so choosing the best sign per test region would be target-driven selection.

## Within-crop check

Only crops containing both label classes contribute to these unweighted means of individual-crop AP.

| Region | Two-class crops | Original | Inverted CT | Shuffled CT | Uniform score |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc1667 w013 | 3 | 0.194 | 0.304 | 0.165 | 0.175 |
| PHerc1667 w018 | 4 | 0.561 | 0.380 | 0.408 | 0.420 |
| PHerc1667 w023 | 2 | 0.505 | 0.254 | 0.302 | 0.311 |
| PHerc1667 w028 | 4 | 0.735 | 0.446 | 0.433 | 0.485 |
| PHerc0841 pilot | 1 | 0.535 | 0.597 | 0.640 | 0.624 |

On the sole PHerc0841 crop containing ink, inversion remained below uniform-score AP and shuffled-input AP. Thus its improved pooled score is insufficient evidence that it identifies ink locations. In PHerc1667, original-input spatial information is useful on several examined windings, with the strongest within-crop separation on w028. Region-dependent behavior remains unresolved.

This diagnostic establishes neither transferable polarity selection nor a new reading. A release claim would require a rule selected outside the evaluated target regions and prospective evaluation. Physical scan-reference uncertainty from the PHerc0841 source investigation also remains.

[Complete per-crop scores, controls and hashes](result.json)

All computations used cached inputs on the existing remote CPU host. No dataset payloads were copied to the Mac.
