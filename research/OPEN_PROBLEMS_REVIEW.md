# Herculaneum research review · 28 December 2026

Private working note. Based on the project through b754324, the saved short-piece outputs and the organizers’ published pages. No submission made.

## Decision

Prioritize keeping a growing surface on one winding. Test a change that stops or redirects growth at likely sheet switches before spending more compute on random searches. Keep the ink detector fixed during that comparison. The current evidence supports a short-piece prototype. We have no verified new letters.

## What has worked

- PHerc1203 cross-resolution alignment reached a reported median held-out error of about 4.5 µm. That establishes local registration accuracy only.
- The first three searches logged 96 locations on 16 scrolls and 802.9 cm² of usable area. A separate fourth-round batch produced 39 qualifying pieces from 267 attempts across 15 scrolls, roughly 49 cm² before losses and overlap. These areas cannot be added as unique coverage. PHerc0257 repeated on retracing but failed both extension criteria. See [the log](LOG.md#round-four-batch-1-result-and-one-lead).
- Re-scoring the saved [short-piece test](scripts/fresh3.py) reproduced median forward AUC 0.825, median forward advantage 0.280 and 8/10 above 0.75. Two more had too little reference ink. Nine counted pieces came from PHerc0814, listed in Argus-v3 training. PHerc1447 supplied just one. This measures agreement with published ink maps, not letters read or generalization to unfamiliar scrolls.

## New exploratory check

For each counted gi/P_h*.npz, average f and pub over 20 × 20 blocks as in fresh3.py. Use pub > 110 as the reference and finite S for comparable cells. Split by absolute normal distance to the matched reference from [scoregrid.py](scripts/scoregrid.py). Near means under 3 voxels, far means over 8. Omit intermediate distances from both subgroups. Use [inkscore.py](scripts/inkscore.py) AUC only with more than 50 cells of each class. A dash means insufficient data.

| Piece | Near share | Overall AUC | Near AUC | Far AUC |
|---|---:|---:|---:|---:|
| h0 | 60% | .810 | .920 | — |
| h1 | 6% | .553 | .948 | .524 |
| h2 | 45% | .724 | .913 | .508 |
| h3 | 73% | .797 | .880 | .494 |
| h5 | 92% | .896 | .904 | — |
| h6 | 77% | .809 | .872 | .538 |
| h7 | 84% | .892 | .908 | — |
| h9 | 73% | .840 | .920 | .598 |
| h10 | 74% | .864 | .951 | .588 |
| h11 | 97% | .907 | .909 | — |

All six paired comparisons favor near cells. Median AUC is 0.917 near and 0.531 far. All six are PHerc0814. The reference supplies both the distance and the ink-map coordinates, so disagreement can result from faulty correspondence or a bad reference. This cannot establish which surface is physically correct. The two lowest overall scores also have the two lowest near shares.

## Fit to the six official problems

These judgments apply to our current code and evidence. [Organizers’ problem descriptions](https://scrollprize.org/2026_open_problems)

| Problem | Feasibility and next test |
|---|---|
| Mesh tracing | Strongest fit. Compare front.py with a version that pauses at ambiguous connections and checks raw CT fiber continuity before proceeding. |
| Precise surface labels | Feasible small project. Have a second reviewer check disagreement regions in CT without seeing the ink score. Retain uncertain cases separately. |
| Surface prediction | Possible local refinement. Test whether separating merged sheets improves downstream tracing before training a large model. |
| Fiber tracing | Useful supporting experiment. Start with short links across uncertain steps and measure false connections against public traces. |
| Global spiral fitting | Longer term. Test accepted local links as constraints on an existing fitter. No whole-scroll result yet. |
| Direct 3D ink detection | Separate research effort. Current reader uses a traced surface. The two retraining trials missed their acceptance criteria. |

## Next decision test

1. Keep these ten pieces for development. Lock fresh starts across at least three other readable scrolls after checking model training provenance. Include difficult regions and count failed starts.
2. Run the unchanged 100-round tracer and the modified version from identical seeds. Compare against a public baseline on the same regions. Hold the detector and orientation fixed.
3. Report per-scroll correct area per attempted start, severe disagreement rate, ink AUC, runtime and cross-sections at disputed switches. Require more correctly traced area and fewer severe errors without reducing ink AUC before scaling up. A method that just stops sooner can inflate accuracy.
4. Finish the separate 12-window reconstruction comparison under its existing rule. The scorer selects the better side using the reference. Also report results with orientation fixed from geometry to estimate blind-search performance.

## Prize implications

The [open prize page](https://scrollprize.org/prizes) lists monthly Progress Prizes, 3D ink detection, the Paris 4 title and the Grand Prize. First Letters appears in the [winners archive](https://scrollprize.org/winners) and is absent from the current open list. The old 16-scroll file is a historical search list. The Grand Prize has its own 13 targets, including PHerc1447 and PHerc0211. For a Progress Prize, demonstrate a practical improvement with comparative renders, cross-sections, standard mesh output and reproducible instructions. The diagnostic table alone is insufficient. Keep findings private under [project rules](RULES.md).
