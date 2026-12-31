# Private compact context model

An 8,289-parameter CNN with a 63 × 63 pixel receptive field reached mean crop-balanced AP **0.366** on four previously examined PHerc1667 windings. The preceding reflected model scored 0.293, the original CNN 0.272 and matched texture 0.197. The wider model still performs poorly on w029 and w031.

![Evaluation across all six frozen windings; the repeat panel has a different vertical scale](comparison.png)

## Architecture and selection

Five 3 × 3 convolutions use dilations 1, 2, 4, 8 and 16 with widths 16, 16, 16, 16 and 8. SiLU activations precede a final pointwise classifier. A 32-pixel reflection halo supplies context beyond the original crop and is removed from predictions. The receptive field spans about 0.60 mm on the 9.596 µm evaluation grid.

Training reused exactly the 43 training crops and ten validation crops from the preceding experiment. No PHerc1667 labels entered training or checkpoint selection. The fixed 640-update schedule, source-balanced loss, seed 6119 and optimizer were inherited from the existing training routine. Validation selected step 160, with mean winding AP 0.1880. The tests verified output shape, gradient flow and uniform constant-input predictions. This experiment changed both architecture and context size, so the result does not isolate the effect of receptive-field size alone.

## Real-data results

| PHerc1667 winding | Context CNN | Original CNN | Matched texture |
| --- | ---: | ---: | ---: |
| w013 | 0.097 | 0.077 | 0.080 |
| w018 | 0.288 | 0.323 | 0.268 |
| w023 | 0.599 | 0.273 | 0.080 |
| w028 | 0.479 | 0.415 | 0.359 |
| Primary mean | 0.366 | 0.272 | 0.197 |
| w029 | 0.017 | 0.024 | 0.044 |
| w031 | 0.031 | 0.030 | 0.032 |
| Repeat mean | 0.024 | 0.027 | 0.038 |

Each primary winding has six frozen crops and each repeat winding five. The context model improves three primary windings and loses on w018. Its largest improvement occurs on w023. The comparison below includes every frozen w023 crop, with identical 0–1 prediction scales. Label gray marks unreviewed pixels. Bright predictions indicate ink probability.

![All six w023 crops, with CT, new model, previous CNN, texture and reviewed labels](w023-all-crops.png)

Both CNN maps show little contrast on this fixed probability scale. Average precision measures score ordering and can improve even when absolute predictions stay close together. The maps have not been demonstrated to support reading, and their probabilities should not be assumed calibrated. [Per-crop score ranges](w023-ranges.json)

The evaluation also reports each tile separately. Sixteen of the 34 crops contain both reviewed ink and reviewed blank pixels. On those crops, the unweighted mean of individual-crop AP is 0.445 for the context model, 0.381 for the original CNN, 0.391 for the original with reflected inference, and 0.335 for texture. Constant-input AP is 0.318. This check removes score differences between crops from the ranking task. The 18 single-class crops are omitted from this particular comparison because they cannot measure ink-versus-blank ordering. They remain included in the winding-level results.

The architecture was developed after reviewing earlier PHerc1667 results. These figures are retrospective evidence on an examined test set. Broad cross-scroll superiority, independent replication and readable text remain unverified. The current staged label manifest covers PHerc0139, PHerc0814, PHerc1667 and Paris4, all of which have already appeared in training, validation or prior evaluation. A new independent scroll requires an additional verified labeled source.

[Training and validation coordinates, selection history and checkpoint digest](frozen.json) · [Complete evaluation and comparison hashes](result.json) · [Private checkpoint](reflect.pt)

All training, scoring and rendering ran on the existing remote CPU host. Raw CT stayed remote. The public release was not updated.
