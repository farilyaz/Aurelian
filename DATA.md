# Data sources and permissions

The original software in this project is available under the [MIT license](LICENSE). Scan-derived data, images, meshes, reference samples, tables and saved CT frames are distributed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This distinction also applies inside the report and Python-generated figures. Check the source terms before reuse. No endorsement by the organizers is implied.

## Attribution

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Dataset and citation guide](https://scrollprize.org/data#how-to-cite)

We used publicly released scans, segment grids and M7 surface predictions from the Vesuvius Challenge. We cropped CT sections, adjusted display contrast, projected mesh edges, computed flattened means, sampled meshes, extended grids, generated simulated votes and calculated reference offsets. The release includes derived examples and experimental weights. Complete original scan volumes remain with the source archives.

The [raw 3D InkNet weights](research/ink3d/best.pt), [surface classifier weights](research/surface/models.joblib), [Ink3D-9um checkpoints](research/ink3d_9um/checkpoints) and other experimental model weights under `research/remote/runs/` are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) with the dataset attribution below. They use the organizer's [curated ink labels](https://scrollprize.org/data_datasets#ink-labels-2026-07) and released CT. The raw 3D study trained on Paris4 and PHerc0139. The surface study trained on PHerc0139 and evaluated on PHerc0814, PHerc1667 and Paris4. Ink3D-9um trained on public `ink_9um` labels across 29 aligned/native representations of PHerc0139, PHerc1667, PHercParis4 and PHerc0814 and evaluated on held-out windings and validation masks of those scrolls plus a negative PHerc0841 cross-scroll test. Asset URLs, cohort roles and exact reported scores are in the [raw 3D study](research/ink3d/README.md), [surface study](research/surface/README.md), [Ink3D-9um](research/ink3d_9um/README.md) and [experiments index](EXPERIMENTS.md). The `ink_9um` labels and surface volumes are from the public Vesuvius Challenge Hugging Face bucket `scrollprize/datasets` and S3 open-data archive; no raw scan volumes are redistributed here.

| Source | Volume ID | Released examples |
|---|---|---|
| [PHerc0306B](https://scrollprize.org/data_browser/PHerc0306B) | 20250521133212 | Two interactive examples and start 0 |
| [PHerc0211](https://scrollprize.org/data_browser/PHerc0211) | 20250821151803 | Start 1 |
| [PHerc0841](https://scrollprize.org/data_browser/PHerc0841) | 20250821151531 | Starts 2 and 3 |
| [PHerc1447](https://scrollprize.org/data_browser/PHerc1447) | 20250521151220 | Starts 4 and 5 |
| [PHerc0814](https://scrollprize.org/data_browser/PHerc0814) | 20250804134230 | Seven paired starts |
| [PHerc0139](https://scrollprize.org/data_browser/PHerc0139) | 20250728140407 | Twelve transfer windows |

[Start list](tools/benchmark/starts.json) records source labels, row and column origins, scroll IDs and volumes. Add 31 to the row and 36 to the column to locate each seed in its reference grid. [Window list](tools/ph139/windows.json) gives the original PHerc0139 crop identifiers and locations. Window index 7 is w051. The seven PHerc0814 input archives hold the reference and exact seed indices under ref, y and w. See [the guide](GUIDE.md) for coordinate conventions.

Python, NumPy, SciPy, Pillow, tifffile and the optional native VCD decoder are external dependencies under their respective licenses. No native binaries are bundled. Claude and Codex assisted with implementation, testing and documentation.

## SwitchBench replay

[PHercParis4](https://scrollprize.org/data_browser/PHercParis4), volume 20260411134726. Mesh coordinates are in level 2 voxels (9.6 µm). We sampled level 4 CT along local normals and rotated, centered and quantized local mesh windows for the viewer. The viewer also transforms the reference transitions and alarm points. No raw CT for this experiment is bundled.

Credit to Colin Mark Robinson for [SwitchBench-natural and the scorer](https://github.com/colinrobinson-labs/scroll-audits/tree/db465df24eaba9372f106f81aaba27579e13307c), including the event labels, strata and comparison alarm sets. The upstream code is MIT. Derived label data and the replay data retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [Vesuvius Challenge source bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/spiral/PHercParis4/unverified_patches) for the original patches.

The fitted Extra Trees models (`switchbench/model_geo.joblib` and `switchbench/model_ct.joblib`) are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They were trained on the SwitchBench-natural v0 labels over the PHercParis4 volume and are reference detectors; their alarms on other scrolls are review candidates, not ground truth.

## PHerc0139 adjacent winding case

The published PHerc0139 w045 and w046 `-t2` tifxyz meshes and the published w046 surface render use volume 20250728140407 at 9.362 µm. Source URLs and TIFF SHA-256 hashes are listed in [the result](cases/pherc0139-w045-w046/result.json). The case distributes derived visual comparisons under CC BY-NC 4.0. Attribution goes to the Vesuvius Challenge and its PHerc0139 scan and segment contributors. The duplicate winding report is credited to [the Villa issue and Ghostkit audit](https://github.com/ScrollPrize/villa/issues/3060).
