# Private PHerc1667 transfer experiment

The preceding private studies scored only new Paris4 windings. This experiment trains on PHerc0139 and Paris4, validates on PHerc0139 w041 and PHerc0814 46527, and withholds all of PHerc1667 for fitting and checkpoint selection. PHerc0814 has appeared in earlier diagnostics. The four PHerc1667 test windings are w013, w018, w023 and w028, with six intended reviewed tiles per winding. Earlier PHerc1667 evaluations on w029 and w031 played no role in fitting or validation. [Organizer's aligned ink labels](https://scrollprize.org/data_datasets#ink-labels-2026-07)

## Matched controls

- A 9-plane surface CNN uses depth reversal augmentation and averages both orientations at inference. A center-plane CNN repeats the experiment with the same schedule and local convolutions.
- A center-plane texture ExtraTrees model sees the same training tiles. Released texture and depth scores, plus center intensity, provide additional controls.
- Training alternates PHerc0139 and Paris4. It uses reviewed positive and blank masks only. The checkpoints maximize mean winding crop-balanced AP on the two validation windings.

Use the same labeled mask for every prediction on each held-out crop. Report crop-balanced AP, point AP and ROC AUC by winding and do not pool unrelated trials. Pair the bootstrap at crop level. These are public annotation data withheld locally, with several regions per winding. This is a surface-conditioned experiment, and its pixel scores measure no reading outcome.

## Gate for updating the release

Keep this experiment private unless all four windings have usable scores, the depth CNN beats the strongest matched or released non-depth control by at least 0.010 in mean crop-balanced AP, and it wins that comparison on at least three windings. Also require positive lower paired bounds against matched texture on at least two windings. Check performance against released depth separately before considering release. The tests use the current remote CPU host and allocate no GPU.

Reproduction uses `stage_ink_cross_scroll.py train`, `ink_cross_scroll.py freeze`, `stage_ink_cross_scroll.py test`, and finally `ink_cross_scroll.py test`. The frozen manifest and weight hashes are written before the PHerc1667 scorer runs. This order prevents the held-out report from steering checkpoint selection.
