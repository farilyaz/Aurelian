# Private nine-plane context model

A 9,441-parameter context network was trained on the same 43-crop cohort, with the same ten validation crops, as the center-context experiment. It combines nine depth planes with the 63 × 63 pixel spatial receptive field. Training randomly reverses depth order. Inference averages forward and reversed depth predictions.

The fixed 640-update schedule selected step 80 at mean winding validation AP 0.3224. PHerc1667 labels remained excluded from fitting and checkpoint selection. The architecture was proposed after examining earlier PHerc1667 results, so this is retrospective evaluation.

| PHerc1667 winding | Nine-plane context AP |
| --- | ---: |
| w013 | 0.125 |
| w018 | 0.317 |
| w023 | 0.055 |
| w028 | 0.250 |
| Primary mean | 0.187 |
| w029 | 0.018 |
| w031 | 0.073 |
| Repeat mean | 0.046 |

The primary mean falls below original texture at 0.197 and the center-context model at 0.366. The repeat mean exceeds original texture at 0.038, driven by w031, where the new model scores 0.073 versus 0.032. It remains weak on w029. This is a tradeoff across examined regions and supports no broad model replacement.

[Frozen training manifest and selection](frozen.json) · [Complete evaluation](result.json) · [Weights](reflect.pt)

Load this checkpoint with `ContextNet(9)`. Use the recorded nine-plane normalization and reversal-averaged `forward(..., depth=True)` helper. The center-plane reading renderer has not been validated for this model. Training and testing ran on the existing remote CPU host.
