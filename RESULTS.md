# Evidence and limitations

The goal is to help a reviewer identify and remove a suspect branch while preserving the rest of a surface. The trials use the project's original tracer as the comparator. There is no claim of a validated improvement over a community tracer or independent manual editing.

## Simulated review on PHerc0139

Eleven of twelve previously selected windows grew. The failure at w031 remained in the denominator. Before any masking, 34,330 of 36,402 cells had comparable reference points. Of those, 21,244 were near and 7,327 far. The windows favor readable regions.

The simulation requests a decision every sixteenth cell in both directions, centered on the seed. A near cell is under 3 voxels from the reference along the surface normal. A far cell is over 8. The simulation protects near cells, rejects far cells and abstains otherwise. A weighted graph spreads these decisions between adjacent vertices, weakening links around sharp bends. The score is a signed influence, not a calibrated probability.

We exclude all requested positions and their four-cell neighborhoods. There were 120 decisions among 154 requests. Nearby points are correlated and both the simulated decisions and evaluation use the same reference.

| Threshold | Near retained | Far removed | Grid placements meeting both goals |
|---|---:|---:|---:|
| 0.10 | 16,741 / 17,217 | 2,903 / 6,096 | 15 / 16 |
| 0.25 | 16,959 / 17,217 | 2,002 / 6,096 | 16 / 16 |

The goals were 95% near retention and 20% far removal, pooled. The 16 placements shift the grid by 0, 4, 8 or 12 cells on each axis. At 0.25, w051 retained just 41.4% of near cells. Only three references passed a 90% M7 support check. A reference surface can itself cross sheets. Agreement does not certify physical identity.

![Per-window retention and rejection rates](figures/transfer.png)

[All growth outcomes](tools/transfer.csv) · [Every offset](tools/ph139_offsets.csv) · [Reference support](tools/transfer_support.csv)

## Starting position on PHerc0814

At the same seven sites we compared the neighborhood average with the selected mesh vertex. Both used the same local tangent estimate and 100 rounds. The change reduced failed starts from two to one. Near cells increased from 13,147 to 19,462, and far cells decreased from 4,467 to 2,525. Four less displaced sites gained only 122 near cells while adding 357 far cells. The three larger displacements motivated the study.

![Three displaced seeds and their paired traces](figures/seeds.png)

[Seven paired outcomes](tools/seeds.csv)

## Conditional restart

We compared the patch initializer at all six earlier benchmark sites. Final counts include the initial points. The near and far columns exclude the central 7×7 trace cells and reference matches within four steps along both axes. Failed growth below 50 cells receives no score. The baseline and patch each had 100 rounds.

| Site | Original final | Patch final | Original near / far | Patch near / far |
|---|---:|---:|---:|---:|
| PHerc0306B 0 | 8 | 0 | Failed | Failed |
| PHerc0211 1 | 5,801 | 6,048 | 4,615 / 106 | 4,633 / 126 |
| PHerc0841 2 | 3,367 | 0 | 914 / 1,789 | Failed |
| PHerc0841 3 | 4,021 | 4,425 | 1,188 / 2,255 | 1,700 / 1,978 |
| PHerc1447 4 | 3 | 5,468 | Failed | 3,284 / 541 |
| PHerc1447 5 | 4,634 | 4,986 | 3,550 / 149 | 3,774 / 97 |

The two earlier pilot stalls grew to 3,334 and 147 cells with a patch. Of the two additional stalls, PHerc1447 grew from 18 supported starting points, while PHerc0306B required rotation to grow. That rotation had 2,230 far cells among 5,961 scored. Thus the patch helped three of four historical stalls, with extra geometry and prior knowledge of the failures. Site 2 explains why the fallback must not override a working trace. Neither PHerc0841 reference reached 65% M7 support.

The secondary triangle check estimates Euclidean distance using the 16 triangles with nearest centroids, ignoring long or degenerate edges. It cannot distinguish overlapping windings. Both metrics use the same reference. A blinded comparison on unseen regions should measure actual switches, retained area and reviewer time before drawing conclusions about reading.

[Two pilots](tools/patch_report.md) · [Six comparisons with triangle counts](tools/patch_compare.csv) · [Reference support](tools/reference_support.csv)
