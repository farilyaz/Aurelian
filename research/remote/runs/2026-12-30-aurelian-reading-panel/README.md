# Private PHerc1667 detection and reading audit

Aurelian's frozen center-plane CNN found a connected component on w028 at level-2 coordinates **x=5925, y=2404, width=60, height=40**. All **1,059** pixels in that component fall inside the organizer's reviewed ink mask. The box is about 0.58 by 0.38 mm at 9.596 µm per pixel. This is a localized detection of annotated ink and does not identify a complete character. The strongest illustrated component was selected after overlaying the published labels. Other components stay in the saved ledger.

![Matched CT, frozen-threshold CNN and organizer annotation for the same w028 region](w028-closeup.png)

## Detection at the same blank-pixel false-positive rate

| PHerc1667 panel | Center CNN recall at 5% FPR | Matched texture | CNN with shuffled input |
| --- | ---: | ---: | ---: |
| w013 | 7.5% | 7.6% | 4.4% |
| w023 | 6.0% | 3.3% | 4.7% |
| w028 | 11.1% | 5.5% | 6.5% |

The 512 × 768 panels center on the original held-out tile with the most reviewed ink in each selected winding. The ROC comparison uses reviewed pixels from those larger panels. The chosen windings and illustrative boxes make this a localization audit. The matched-FPR numbers are retrospective, separate from the frozen threshold chosen on PHerc0139 and PHerc0814. The score maps use the same frozen 128-pixel network and texture model with overlapping valid cores. Missing CT chunks are excluded. [ROI and calibration counts](report.json) · [Matched-FPR metrics](matched-fpr.json) · [w028 region ledger](w028-regions.csv)

## Optical reading

The optical reader is Chase Hendrick's pinned `letters-v2-real` model. It sees the predicted ink map only and uses no Greek language model. The two Aurelian panels and an aligned organizer-map crop were compared with shuffle and phase controls. Every small-panel trial returned the reader status `none`. Expanding w023 to a roughly 19.7 × 7.4 mm strip did not produce retained Aurelian letters at 110 or 170 pixels of assumed letter height on the 19.192 µm grid. The organizer crop on the same strip also stayed at the null level. [Small-panel audit](ocr-narrow/summary.json) · [Wide-panel audit](wide/ocr/summary.json) · [Pinned optical reader documentation](https://github.com/ChaseHendrick/Scrolls/blob/c1361e4224bd7749d63ba94d5155e055f5003763/docs/letter-reader.md)

The positive control used whole organizer maps at 38.384 µm per pixel and 86 pixels per letter, a physical letter height of approximately 3.3 mm. The reader's own controls passed on both w013 (124 retained, at most 35 in six nulls) and w023 (224 retained, at most 58 in six nulls). These are optical-reader counts on organizer output. We have neither verified the reader's proposed strings against the edition nor accepted them as transcriptions. [w013 positive control](organizer-control/w013.json) · [w023 positive control](organizer-control/w023.json) · [Organizer's PHerc1667 description](https://scrollprize.org/data_browser/PHerc1667)

On w013 we also tested a 29.5 × 9.8 mm strip selected from two lines in the full organizer map. At the same line positions and scale, the organizer crop retained six optical signs and returned `too_few`. Aurelian retained one sign, which appeared equally often in one of its six null controls. Its box overlapped an organizer sign, but the two glyph assignments disagreed. The texture model retained zero signs. These results do not establish a letter or a transcription. [Inputs to the same-lines comparison](guided/ocr/w013-ocr-inputs.png) · [Precise crop and reader rows](guided/ocr/reference-lines.json) · [Matched box comparison](guided/ocr/concordance.json)

## Native-resolution inputs

The four Paris4 windings used in the previous cross-scroll model supplied 24 paired crops with 2.4 µm lateral sampling. For each of nine corresponding depth planes, native 4 × 4 block averages agreed with the 9.6 µm inputs. The lowest plane-level Pearson correlation was 0.99989. The staging step read about 695 MB on the remote host. Labels remain on the original review grid. [Source URLs, coordinates and array hashes](native/manifest.json)

We trained two compact CNNs on 18 crops from three Paris4 windings and selected checkpoints using six crops from Paris4 w06. Both models saw the same coarse image and masks. The native-detail arm also received two features computed from each native 4 × 4 block of the center plane: intensity standard deviation and mean absolute neighbor contrast. The coarse arm received zeros in those channels. At inference, a shuffled-detail control permuted the two extra inputs together within each crop while retaining the original coarse image. The two selected 480-step checkpoints scored 0.1724 (coarse) and 0.1674 (native detail) on w06 by crop-balanced AP. The earlier center CNN and matched texture comparator were fit on a broader Paris4 and PHerc0139 cohort, so the matched coarse arm is the appropriate control for attributing changes to the two features. [Training provenance and checkpoint digests](native/frozen.json)

| PHerc1667 winding | Coarse CNN | Native detail | Shuffled detail | Existing Aurelian CNN | Matched texture |
| --- | ---: | ---: | ---: | ---: | ---: |
| w013 | 0.067 | 0.107 | 0.067 | 0.077 | 0.080 |
| w018 | 0.269 | 0.265 | 0.290 | 0.323 | 0.268 |
| w023 | 0.127 | 0.130 | 0.108 | 0.273 | 0.080 |
| w028 | 0.401 | 0.367 | 0.386 | 0.415 | 0.359 |
| Mean | 0.216 | 0.217 | 0.213 | 0.272 | 0.197 |

Entries are crop-balanced average precision over six real crops per winding. PHerc1667 stayed out of training and checkpoint selection. This ablation reused the previous PHerc1667 test regions, so it is a follow-up on an examined test set. The two native features helped on w013 and reduced AP on w028. Their 0.0015 gain over the matched coarse arm averaged across windings does not justify replacing the existing CNN. Scoring remained at 9.596 µm because these masks contain no finer review labels. [Full 24-crop result and source hashes](native/result.json)

All computations ran on the existing remote CPU host. The case used no newly rented GPU. The public Aurelian release remains at its reviewed snapshot.

## Spatial and depth controls

The existing center CNN was audited again on all 24 PHerc1667 crops with fixed weights. Intensity-preserving controls shuffled individual pixels or 16 × 16 blocks while applying the same permutation to every depth plane. Other controls substituted nearby slab planes or constant CT intensities. The uniform-score control gives the crop-weighted reviewed ink prevalence.

![Whole-crop and interior control results](signal-controls.png)

Whole-crop AP was 0.272 for Aurelian, 0.197 for matched texture, 0.211 for shuffled blocks and 0.232 for shuffled pixels. Constant CT yielded 0.221, above the uniform-score value of 0.199. This exposes a contribution from positional effects or annotation distribution in the cropped evaluation.

Excluding an eight-pixel border from every crop reduced Aurelian AP to 0.233 and matched texture to 0.182. The constant-CT and uniform-score controls both scored 0.185 on these interiors. Aurelian still exceeded the spatially shuffled controls, which scored 0.195 for blocks and 0.208 for pixels. A plane eight original depth indices earlier scored 0.233, essentially equal to the nominal center plane. The experiment supports spatially informative detection within the surface slab, while its depth specificity remains unresolved. It provides no independent transcription evidence. These regions were examined in previous experiments and have six crops per winding. [All winding metrics, coordinates and checkpoint hashes](signal-controls.json)

## Reflected inference context

We added a seven-pixel reflected halo after the frozen network's original normalization, then removed the halo from its output. This exceeds the six-pixel receptive-field radius. Across all 24 crops, the interior probabilities matched original inference exactly, with maximum absolute error 0. Constant CT produced exactly uniform predictions at every position. Reflection supplies an artificial continuation at crop edges. Acquiring real adjacent CT is the stronger boundary treatment when available.

| PHerc1667 winding | Original CNN | Reflected CNN | Matched texture |
| --- | ---: | ---: | ---: |
| w013 | 0.077 | 0.091 | 0.080 |
| w018 | 0.323 | 0.304 | 0.268 |
| w023 | 0.273 | 0.222 | 0.080 |
| w028 | 0.415 | 0.426 | 0.359 |
| Mean | 0.272 | 0.261 | 0.197 |

The whole-crop comparison uses identical reviewed pixels and crop weights for all methods. Removing artificial padding structure lowers Aurelian's aggregate score and preserves its advantage over matched texture on these four windings. These results are retrospective on previously examined regions. [Detailed ablation, invariance checks and provenance](padding-ablation.json)

The repeat test on w029 and w031 remains unfavorable. Reflected inference averaged 0.028 AP, the original CNN 0.027, texture 0.038 and constant-input inference 0.032. Thus the padding correction fixes the demonstrated boundary behavior but does not rescue generalization on these two windings. The comparison uses the prior frozen crops. A broader superiority claim and public model replacement remain unsupported. [Repeat results and crop manifest](padding-repeat.json)
