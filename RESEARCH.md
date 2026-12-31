# Research evidence

| Track | Delivered evidence | Open comparison |
| --- | --- | --- |
| Winding continuity | Real PHerc0139 correction with matched flattened and axial CT, coordinate-preserving tifxyz export, and SwitchBench event replay | Blinded review with winding-level error, retained area and reviewer time |
| Flattening | Four charts with edge stretch, independent diagonal stretch, area error and flip counts | Compare against Villa's UV workflow on the same patches and test global overlaps |
| Surface ink | Ordered-depth comparison against center texture and a reversal control using published aligned slabs | Compare a pinned published surface checkpoint using the same masks and registrations |
| Raw 3D ink | Paris4 pilot and two-scroll replication with frozen scores and a compact checkpoint | Evaluate a larger eligible cohort and new independent reading regions |
| Surface-volume ink (Ink3D-9um) | 6.32M-param hybrid 3D-stem + 2D U-Net trained on all 29 public 9 µm representations; held-out winding pixel AP 0.797/AUROC 0.881, pooled AP 0.789; complete valmask AP 0.680; cross-scroll PHerc0841 negative (AUROC 0.578) | Improve unseen-scroll transfer, test more external scrolls, and build a raw-CT crop-only model for the 3D Ink Detection Prize |
| Reading | Image-linked ledger with uncertainty and editorial statuses | Collect aligned line images and independent transcriptions for OCR validation |

Use surface and winding labels for geometry. Use aligned slab ink masks for surfaces. Use raw-volume points and independently registered label projection for raw 3D detection. Record the actual acquisition, physical coordinates, resolution, mask semantics and license. A different scan of the same physical material does not make an independent test set. [Curated datasets](https://scrollprize.org/data_datasets) · [Ink detection tutorial](https://scrollprize.org/open_problems/ink_detection)

The CUDA and CPU mixed-scroll runs use the same 1,125 training cubes and 16 PHerc1667 crops. CUDA improved on the CPU run and still trailed ExtraTrees. The surface experiment addresses a narrower question with an existing unwrapped surface. Neither set of voxel or pixel scores establishes new readable text. [Ink3D-9um](research/ink3d_9um/README.md) · [Raw results](research/ink3d/README.md) · [Surface protocol](research/surface/README.md) · [Complete experiments index](EXPERIMENTS.md)

For the December entry, lead with the applied correction, local chart metrics and paired images. The primary next experiment is an independently adjudicated winding edit against ordinary workflow on matched regions. The Grand Prize direction requires substantially larger connected recto coverage and papyrologist-verified columns. [Official judging guidance](https://scrollprize.org/prizes#progress-prizes)
