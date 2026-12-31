# Aurelian
## Surface review and compact ink detection under cross-scroll distribution shift

**Private research manuscript | 30 December 2026 | Aurelian project**

### Abstract

Reliable virtual unwrapping requires both sheet continuity and an ink detector that transfers between scrolls. Using EduceLab-Scrolls and organizer datasets, we study these linked requirements through a reviewer-guided mesh correction workflow, reproducible sheet-switch alarms and compact surface-slab models. On SwitchBench-natural v1, CT-plus-geometry alarms detect 47 of 213 counted events at 0.1584 false alarms per 100 mm. Exploratory peak selection increases this to 54 events, including 14 gradual transitions, at 0.2254 false alarms per 100 mm. A separate 8,289-parameter ink model reaches mean crop-balanced average precision of 0.366 on four examined PHerc1667 windings, compared with 0.197 for its texture comparator. Transfer remains unstable. On a small PHerc0841 pilot the context model scores 0.123, while texture scores 0.322. Longer training selects the same checkpoint, expanded training reduces primary performance, and a nine-plane model exchanges primary performance for gains on repeat regions. We document sparse-label handling, inference-context corrections, negative controls and unsuccessful optical reading trials. The contribution is a reproducible account of localized progress and its transfer limits. Verified new text and translation remain unachieved.

### 1. Introduction

Carbonized papyri pose coupled geometric and appearance problems. A surface trace can move onto an adjacent winding, while a detector can learn acquisition-specific texture cues. Either failure can compromise a flattened reading. We therefore examine the complete chain from surface review through ink scoring to optical reading.

The project name honors Aurelian under the title Restitutor Orbis, Restorer of the World, as chosen by the project owner. Our technical objective is to preserve a traceable connection between CT evidence, surface decisions and any eventual textual interpretation.

Three contributions emerge from the current evidence. First, a mesh-review workflow supports conservative exclusions while preserving retained source coordinates. Second, a sheet-switch detector and replay make successes and gradual-switch failures inspectable on a community corpus. Third, compact ink experiments expose substantial differences between within-scroll gains, cross-scroll transfer and readable output. The strongest conclusions are restricted to the evaluated regions.

### 2. Related work and scientific context

Parker and colleagues investigated recovering carbon-ink signals from Herculaneum micro-CT using computational analysis [1]. Parsons and colleagues subsequently presented EduceLab-Scrolls and a pipeline connecting volumetric scans, surface geometry and supervised ink labels [2]. These works motivate testing geometric fidelity and ink classification together. Data used in this study include EduceLab-Scrolls material accessed through the Vesuvius Challenge.

Our tree comparators use extremely randomized trees, introduced by Geurts, Ernst and Wehenkel [3]. Their randomized ensembles provide a strong small-data baseline for the geometry and texture features considered here. Our experiments assess whether compact neural models improve on such controls under the available annotations.

The spatial model follows the general use of dilated convolutions to aggregate context without reducing output resolution [9]. Precision-recall analysis is especially relevant to the imbalanced ink task [10]. We report AP alongside class counts, ROC AUC where informative, and controls for differences in prevalence between crops.

The current organizer datasets include spiral inputs, surface labels and ink annotations [4]. Scroll ink labels originate in manual strokes and iterative pseudo-labeling. Agreement with those labels therefore measures annotation agreement under that process. Independent textual confirmation requires additional evidence.

SwitchBench-natural supplies a community event corpus and scorer for sheet-switch alarms [5]. We use its event matching, patch event cap and false-alarm deduplication. The organizer's published PHerc1667 reading provides background and positive-control material [6]. A pinned independent optical reader supplies a further diagnostic [7]. Existing organizer readings are attributed to their original investigators.

### 3. Data, cohorts and evidence boundaries

The principal surface-model training cohort contains 43 crops of size 128 by 128 pixels. Nineteen come from PHerc0139 and 24 from four Paris4 windings. Ten crops from PHerc0139 w041 and PHerc0814 supply validation. Checkpoint selection uses validation scores at fixed intervals.

The primary PHerc1667 evaluation comprises six crops from each of w013, w018, w023 and w028. A repeat evaluation uses five crops each from w029 and w031. These regions have been examined repeatedly during development. PHerc1667 labels remain excluded from optimization and checkpoint selection, but architecture choices informed by prior results make later evaluations retrospective.

An expanded cohort increases Paris4 sampling to 96 crops and retains the same 19 PHerc0139 crops. All original training coordinates and CT hashes are preserved as a subset, and the ten validation crops remain identical.

PHerc0841 supplies an additional transfer pilot outside the training scrolls. Its native CT and label arrays share a 65-plane grid. Their level-2 depth dimensions differ, so the pilot uses native depth plane 32 and explicit lateral reduction. Conflicting physical scan references remain unresolved. The first usable validation-mask sample contains only blank labels. A subsequent supervision-mask pilot contains one mixed-class crop and two blank crops. That follow-up is exploratory and spatially limited.

### 4. Surface review and switch detection

The reviewer-guided workflow marks intended and rejected branches, previews exclusions and exports a corrected tifxyz patch. Retained vertices preserve their original coordinates. In the PHerc0139 w045/w046 case, geometry-derived marks simulate review decisions. The experiment removes 97.0% of nodes within four voxels of an anchor surface while retaining 97.5% of nodes farther than eight voxels. The nominal connected union decreases from 38.367 to 38.354 square centimetres. This supports redundant-coverage suppression. A physically verified larger join and human time savings remain open.

![Figure 1. PHerc0139 proposed exclusions on the same released CT flattening. Burgundy identifies excluded regions. The comparison uses a mask on an existing render, and the anchor assignment is an experimental assumption.](assets/mesh-review.png)

The automatic detector combines mesh geometry with 17-sample CT profiles along surface normals. ExtraTrees models are fitted using physically grouped development folds. Thresholds are calibrated on out-of-fold development scores. Local peaks are smoothed and physically suppressed before the official scorer is applied.

| Detector | Counted hits / 213 | Gradual / 122 | False alarms / 100 mm |
| --- | ---: | ---: | ---: |
| Single-scale bend | 21 | 3 | 0.4874 |
| Aurelian geometry | 43 | 9 | 0.4082 |
| Aurelian CT and geometry | 47 | 10 | 0.1584 |
| Aurelian tuned peaks | 54 | 14 | 0.2254 |
| sheet-guard CT and geometry | 65 | 22 | 0.3838 |
| OneSheet | 76 | 17 | 0.3534 |

The tuned settings use smoothing sigma 0.8 and a three-cell maximum footprint. They were explored on v1, so the larger count is optimistic development evidence. On 85 spatially separated patches, tuned peaks detect 30 of 84 events, including 8 of 47 gradual transitions, at 0.5792 false alarms per 100 mm. Original CT detects 27 events, including 7 gradual, at 0.4010. The increased detection count comes with additional false alarms.

We independently re-scored the saved alarm sets with the current checker and cached upstream corpus. Every full and spatial-subset row matched the saved summary. CT-plus-geometry improves on the stronger geometry model by four counted events. Comparison with the single-bend baseline uses a different starting point and must be identified explicitly.

### 5. Compact ink models and evaluation

The center-plane network uses dilated convolutions over normalized surface CT. The wider context model uses five 3 by 3 convolutions with dilations 1, 2, 4, 8 and 16, widths 16, 16, 16, 16 and 8, SiLU activations and a pointwise classifier. It has 8,289 parameters and a 63 by 63 pixel receptive field. A reflected halo supplies edge context.

Training alternates source groups, balances annotated ink and blank losses, and applies spatial flips. The fixed seed is 6119. AdamW uses learning rate 0.0008 and weight decay 0.01. The main schedule has 640 updates, with checkpoint evaluation every 80 updates. The nine-plane context variant has 9,441 parameters, depth-reversal augmentation and reversal-averaged inference. Its formal suitability for the organizer's volumetric 3D ink task remains unverified.

Crop-balanced AP assigns equal total weight to the reviewed pixels of each crop before pooling. Mean winding AP averages that statistic across windings. We also compute the mean of individual-crop AP on crops containing both classes. Single-class crops remain included in the winding-level analysis.

| PHerc1667 winding | Center context | Nine-plane context | Original CNN | Original texture |
| --- | ---: | ---: | ---: | ---: |
| w013 | 0.097 | 0.125 | 0.077 | 0.080 |
| w018 | 0.288 | 0.317 | 0.323 | 0.268 |
| w023 | 0.599 | 0.055 | 0.273 | 0.080 |
| w028 | 0.479 | 0.250 | 0.415 | 0.359 |
| Primary mean | 0.366 | 0.187 | 0.272 | 0.197 |
| w029 | 0.017 | 0.018 | 0.024 | 0.044 |
| w031 | 0.031 | 0.073 | 0.030 | 0.032 |
| Repeat mean | 0.024 | 0.046 | 0.027 | 0.038 |

The center-context model improves three primary windings and loses on w018. The nine-plane model improves the repeat mean while sharply losing on w023 and w028. No model dominates all tested windings. Across the original 16 mixed-class evaluation crops, the center-context model reaches mean within-crop AP 0.445 versus 0.335 for texture.

![Figure 2. Saved center-context, original CNN and texture comparisons. The repeat panel uses a different vertical scale to keep the difficult low-prevalence results visible.](assets/ink-comparison.png)

### 6. Longer training, expanded data and transfer

A 3,200-update run selects the same step-160 center-context checkpoint as the shorter run, with an identical checkpoint digest. Additional updates alone provide no improvement in that experiment.

Earlier project experiments trained a 143,073-parameter volumetric InkNet on 1,068 Paris4 crops for 8,544 updates per arm. On that earlier holdout, the center model reached crop-balanced AP 0.541 and texture logistic regression reached 0.596. A subsequent two-source model reached 0.163 on an earlier PHerc1667 cohort, compared with 0.230 for ExtraTrees. GPU replication raised the neural score to 0.190, still below that comparator. These historical cohorts and representations differ from the surface experiments above, so the AP values are retained as lineage rather than pooled into a common leaderboard. Their frozen records are included in the evidence index.

The expanded 115-crop model reaches primary mean AP 0.236 and repeat mean 0.025. Texture refit on precisely the same expanded training coordinates and CT hashes reaches 0.201 and 0.028. The original texture model in earlier tables was fitted on 43 crops. These comparators must remain identifiable because their training cohorts differ.

The PHerc0841 supervision-mask pilot admits 9,057 ink-labeled and 38,222 blank-labeled reduced pixels across three crops. A reduced pixel is retained only when all 16 underlying native pixels belong to the organizer mask and agree on the ink label. Raw CT is averaged laterally by four in each direction.

A separate native-grid check exactly reproduced the supplied depth-projection image as max(CT[22:42]) across 196,608 pixels at three fixed locations. This verifies that sampled render relationship. Ink-label alignment and physical scan-reference metadata retain their separate uncertainties.

| PHerc0841 pilot model | Pooled AP | Crop-balanced AP | ROC AUC |
| --- | ---: | ---: | ---: |
| Center-context CNN | 0.112 | 0.123 | 0.156 |
| Original CNN | 0.151 | 0.165 | 0.351 |
| Texture | 0.304 | 0.322 | 0.628 |

The pilot favors texture and exposes a transfer failure in the compact CNNs. Only one crop contains ink, and the physical scan-reference discrepancy limits interpretation. These are local annotation-agreement scores.

A follow-up fitted signed and contrast-invariant multiscale texture ensembles on the original 43-crop cohort. The invariant features were exactly unchanged by contrast reversal across evaluated inputs. Their primary mean AP rose to 0.214, but repeat mean fell to 0.025 and PHerc0841 AP to 0.210. The signed model reached 0.193, 0.032 and 0.324 respectively. Contrast invariance therefore supplies no general transfer solution in these examined samples.

A subsequent spatial follow-up fixed its models, exclusions, seed and primary metric in private commit 844ab4a before fetching six new PHerc0841 crops. Context AP was 0.0838, texture AP 0.1037 and uniform-score AP 0.1062. The primary context-minus-texture difference was -0.0199. Verification recomputed AP and checked crop separation and artifact hashes. A connection reset required a documented transport amendment and resume. This prospective sampling within an already examined scroll reinforces the limited transfer evidence.

A later post-hoc input comparison on those examined regions substituted the verified depth maximum for the center slice. Texture crop-balanced AP increased to 0.145, but mean AP within mixed-class crops increased only from 0.237 to 0.242. Context pooled AP increased to 0.117. These representation changes are exploratory and remain separate from the original prospective result.

### 7. Controls and correctness findings

Spatial shuffling tests whether CT structure contributes beyond intensity distribution. A contrast audit additionally compares raw intensity, inverted CT and complemented scores. On the examined PHerc0841 sample, CT inversion raises crop-balanced AP from 0.123 to 0.469. On its single mixed-class crop, however, inverted-input AP is 0.597, below uniform-score AP 0.624 and shuffled-input AP 0.640. The pooled gain therefore provides insufficient evidence of local ink recognition. Selecting polarity after observing target labels would introduce further target-driven selection.

Sparse Zarr labels caused a practical preparation failure. The first PHerc0841 reader required every ink chunk to exist. The corrected label store honors declared zero fill on HTTP 404 inside an explicit organizer mask, while propagating authorization and server errors. CT and review-mask chunks still require explicit availability. This follows the Zarr v2 representation [8].

We also found that the wider model inherited overlap settings designed for the smaller network. The corrected scanner uses receptive radius 31 and stride 66 for the context model. A constant-image regression check verifies complete coverage, finite predictions and uniform output. A matched rerun preserves CT, model and ROI hashes and reproduces the candidate threshold exactly. This establishes a scanner correction without establishing improved reading.

### 8. Reading, language and translation

Our optical reader operates on predicted ink maps and uses no Greek language model. Trials include shuffled-input and null controls, candidate maps, texture maps and aligned organizer predictions. Published whole-map controls produce substantial optical detections, while several selected small organizer crops remain at null level. Consequently the small-crop trials have limited sensitivity as reading tests.

On the corrected w023 context-model strip, the reader retains zero candidate signs at letter heights 110 and 170. Earlier isolated optical hypotheses disagreed with corresponding organizer hypotheses or remained at null-control level. We accept no transcription from those outputs.

Published PHerc1667 work concerns Greek text [6]. Greek letter recognition, transcription, translation and historical interpretation require distinct validation. A language model could produce plausible completions that exceed visible evidence. We therefore reserve any translation claim for independently supported transcription. No newly deciphered text, title or translated passage is claimed by Aurelian.

An older PHerc1218 candidate also remains unconfirmed. Reproducing its saved geometry comparison found only 66.4%, 71.9% and 77.2% of shared growth cells within three voxels of the reference surface, below the recorded 95% requirement. This fails that confirmation step. It does not establish the absence of text, and the saved marks and depth persistence remain unverified.

### 9. Reproducibility and limitations

The private research record retains source URLs, array and checkpoint digests, crop coordinates, selection histories, raw result tables, model weights and comparison figures. Dataset payloads remain on the remote host. The article links each major result to its experiment record in the accompanying evidence index.

Several limitations govern the conclusions. Samples are small and spatially correlated. Repeated inspection informed architecture and postprocessing choices. Organizer scroll labels include pseudo-label refinement. Surface scores do not establish volumetric crop locality, continuous readable lines or prize eligibility. Mesh exclusions rely on simulated review marks in the evaluated case. Cross-scroll failures persist, and no human productivity trial has been completed. We report no significance test for the wider-context gain.

The public sheet-switch contribution and the private ink experiments have distinct release scopes. This manuscript remains private pending owner review of claims, sources and scan-derived material. Our validation results support continued methodological work, while verified new reading remains outstanding.

### 10. Conclusion

Aurelian provides a surface-review workflow, reproducible switch alarms and compact ink experiments with explicit failure controls. CT cues improve the saved geometry detector's operating point, and wider spatial context improves ink ranking on several examined PHerc1667 windings. Expanded data, longer training, added depth and independent transfer tests reveal substantial limits. Correct sparse-label handling and model-aware stitching are necessary foundations for further reading experiments. The next evidentiary milestone is a prospectively selected region with stable surface identity, reliable ink localization and independently verified text.

### Data and implementation acknowledgment

EduceLab-Scrolls and Vesuvius Challenge contributors supplied scans, annotations and surface assets. Community baseline results are credited in the SwitchBench record. Claude and Codex assisted implementation, experiment orchestration and drafting. Authorship, release permissions and final scholarly review remain with the project owner.

### References

[1] Parker, C. S., Parsons, S., Bandy, J., Chapman, C., Coppens, F. and Seales, W. B. (2019). From invisibility to readability. Recovering the ink of Herculaneum. PLOS ONE 14(5), e0215775. https://doi.org/10.1371/journal.pone.0215775

[2] Parsons, S., Parker, C. S., Chapman, C., Hayashida, M. and Seales, W. B. (2023, revised 2024). EduceLab-Scrolls. Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. arXiv:2304.02084v4. https://arxiv.org/abs/2304.02084v4

[3] Geurts, P., Ernst, D. and Wehenkel, L. (2006). Extremely randomized trees. Machine Learning 63, 3-42. https://doi.org/10.1007/s10994-006-6226-1

[4] Vesuvius Challenge. Curated Datasets and ink-labels documentation, July 2026. Accessed 30 December 2026. https://scrollprize.org/data/datasets/ink-labels-README.md

[5] Robinson, C. M. SwitchBench-natural event corpus and scoring kit. scroll-audits, pinned evaluation source db465df24eaba9372f106f81aaba27579e13307c. https://github.com/colinrobinson-labs/scroll-audits/tree/db465df24eaba9372f106f81aaba27579e13307c/results/switchbench_natural_v1_leaderboard

[6] Vesuvius Challenge (2026). An entire Herculaneum scroll has been read for the first time. https://scrollprize.org/firstscroll

[7] Hendrick, C. Scrolls optical letter-reader documentation, pinned commit c1361e4224bd7749d63ba94d5155e055f5003763. https://github.com/ChaseHendrick/Scrolls/blob/c1361e4224bd7749d63ba94d5155e055f5003763/docs/letter-reader.md

[8] Zarr developers. Zarr Storage Specification Version 2. https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html

[9] Yu, F. and Koltun, V. (2016). Multi-Scale Context Aggregation by Dilated Convolutions. ICLR 2016, arXiv:1511.07122. https://arxiv.org/abs/1511.07122

[10] Saito, T. and Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
