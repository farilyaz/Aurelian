# PapyrusDrift

**Inspect and repair suspected sheet jumps in virtual papyrus meshes.** A surface tracer can stay on papyrus while drifting onto the next winding. PapyrusDrift lets a reviewer inspect neighboring CT slices, mark which branch to follow and preview a proposed cut before exporting a revised tifxyz mesh.

[Illustrated report](PapyrusDrift.pdf) · [Usage and reproduction](GUIDE.md) · [Results and failure cases](RESULTS.md) · [Data credits](DATA.md)

**New · [Replay 213 sheet switches in 3D](https://github.com/farilyaz/PapyrusDrift/raw/refs/heads/main/switchbench/explorer.html)** · Save the HTML and open it locally. The CT detector caught 47 of 213 switches, including 10 of 122 gradual ones. [Compare methods, inspect misses and reproduce the scores](switchbench/). The PDF covers the earlier editing and tracing study.

![PHerc0306B flattened fibers before and after a simulated mask](figures/fibers.png)

*PHerc0306B, trace f0. Identical CT contrast and coordinates. The illustrated 0.10 mask omits 2,217 of 13,866 cells. The more conservative 0.25 example below omits 1,676.*

## Adjacent winding case

The PHerc0139 w045/w046 test reduced coincident coverage on retained w046 from 84.7% to 14.9%. The proposed mask did not enlarge the geometric join. See the [matched flattened CT before and after, with measurements](cases/pherc0139-w045-w046/).

## Try it without installing anything

[Download the repository](https://github.com/farilyaz/PapyrusDrift/archive/refs/heads/main.zip), extract it and open **tools/review.html** locally. The page contains five proposed cuts with nine XY sections each. Move through the slices, toggle the mesh, choose **Same sheet**, **Different sheet** or **Undecided**, and save your CSV. No server is needed. The first example starts with simulated votes. Open **tools/new_review.html** for five unlabeled locations on a different mesh.

## Preview a cut

Run from the repository root with Python 3.12. On Windows use the virtual environment’s Scripts directory for activation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
cd tools
python papyrusdrift.py stress/0306B_f0.npz preview --marks example_marks.csv --threshold .25 --preview
```

Open **preview/review.png**. Orange shows proposed exclusions. Check the five regions against the CT before exporting. To try your decisions, replace example_marks.csv with the file downloaded from review.html and use a fresh output directory.

```sh
python papyrusdrift.py stress/0306B_f0.npz revised --marks example_marks.csv --threshold .25
```

The example keeps 12,190 vertices. The tool preserves the input and writes a new mesh with holes. It never fills in missing papyrus. See [the guide](GUIDE.md) for your own mesh, a blank review, optional tracing and exact output fields.

## What changed in the tests?

| Study | Finding | Main limitation |
|---|---|---|
| 12 PHerc0139 windows | 98.50% of near cells retained and 32.84% of far cells removed at 0.25 | Votes were simulated. One window retained only 41.4% of near cells. |
| Seven PHerc0814 seed pairs | Far cells fell from 4,467 to 2,525 when starting from the selected vertex | Four less displaced sites added 357 far cells. |
| Four historical stalls | Three grew past 50 cells after patch initialization | The patch supplies additional known geometry. Growth can still switch sheets. |

Near and far describe agreement with a reference surface, below 3 and above 8 voxels respectively. Real human accuracy, time savings and better reading remain unverified. These experiments compare against our own tracer.

![XY intersections before and after review with reference distance maps](figures/comparison.png)

*Selected error-centered XY crops. Mesh intersections are shown before and after masking. The full maps show near cells in teal, far cells in red and unscored cells in gray.*

## Verify the release

From the repository root with the virtual environment active, run `python tools/verify.py`. The suite uses only saved data and rewrites the derived result tables. Optional Node checks exercise both viewer exports. No GPU, scan download or native decoder is required for these tests.

December 2026 Vesuvius Challenge Progress Prizes · Virtual unwrapping · [MIT code](LICENSE) · [Scan-derived content and attribution](DATA.md)
