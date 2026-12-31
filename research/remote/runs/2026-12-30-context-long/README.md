# Private longer-training check

The 8,289-parameter context model was trained for 3,200 updates, five times the preceding 640-update schedule. Validation still selected step 160 with mean winding AP 0.1880. The selected checkpoint has exactly the same SHA-256 as the preceding experiment. The longer schedule produced no replacement model.

Training retained the same 43 training crops, ten validation crops, seed 6119, source balancing, augmentation and optimizer. Validation was scored every 80 updates. No PHerc1667 labels entered checkpoint selection.

The final held-out evaluation reproduced primary mean AP 0.366 and repeat mean AP 0.024. Texture scored 0.197 and 0.038 respectively. Later validation scores fluctuated below the best early checkpoint, ending at 0.1592 at step 3200. Increasing the number of updates alone did not improve this experiment.

[Full selection history and checkpoint digest](frozen.json) · [Per-winding and per-crop evaluation](result.json) · [Selected weights](reflect.pt)

The per-crop evaluation provides an additional diagnostic. Among 16 crops containing both reviewed classes, mean within-crop AP is 0.445 for the context model and 0.335 for texture. Single-class crops remain included in winding-level metrics but are omitted from the within-crop comparison. The earlier report includes the source comparison images.

These are retrospective results on the existing six PHerc1667 windings. Independent regions, broader training data and readable output remain outstanding. Training and evaluation completed on the existing remote CPU host. Raw datasets stayed remote.
