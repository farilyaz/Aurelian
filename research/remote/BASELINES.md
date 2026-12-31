# Can a local texture statistic explain the ink signal?

Use these CPU controls before committing GPU time to [the Paris4 pilot](PARIS.md). They require the same direct-point manifest as the neural comparison. They read local records only. Run actual data experiments on the remote CPU host, using Python 3.12, PyTorch and [the pinned dependencies](requirements-cpu.txt).

## Validation

```sh
python test_baselines.py
python baselines.py paris96/manifest.jsonl --freeze paris96-validation.json
```

The second command prints the validation report and creates a new lock file. The command refuses to replace an existing file. Omit `--freeze` during exploratory validation. Use separate runs and locks for 4.8 and 9.6 µm. The direct annotations specify which centers to score. No mesh, spatial coordinates, point IDs, crop identifiers, label neighborhoods or neighboring crops enter any predictor.

| Score | Question |
| --- | --- |
| train_prior | How does a constant predictor rank? Its AP equals evaluation ink prevalence. |
| intensity | Can higher raw intensity at the center explain the labels? This uses the same 0–1 scale as compare.py. |
| contrast | Does a bright center relative to its immediate 3³ neighborhood suffice? |
| intensity_lr | Does the training set favor brighter or darker centers? |
| texture_lr | Does a linear combination of local features suffice? |
| texture_trees | Do interactions among the same features help? |

Each labeled center gets 40 features. The first is raw intensity divided by 255. For radii 1, 2 and 4 voxels the extractor uses a cube of side 3, 5 or 9. It measures the center minus the local mean, that difference divided by local standard deviation plus one, local mean, standard deviation and fraction strictly darker than the center. For the 13 opposing pairs of lattice directions it computes the absolute half-difference between the endpoints and the signed center deviation from their midpoint. Each quantity contributes its minimum, mean, maximum and standard deviation across pairs. Reflected boundary padding stays inside the input crop. The summaries are invariant to axis permutations and flips up to rounding.

The two logistic regressions standardize training features and use L2 regularization with alpha 1. The forest uses 128 ExtraTrees, square-root feature selection, minimum leaf size 5 and seed 731. Each fit balances class weights using only training labels. All labeled sites are retained during scoring. No training decision depends on validation or test labels.

## Reading the result

Compare `val.metrics` with `segments.Paris4-val` from [compare.py](compare.py) using the same manifest. Confirm that site and ink counts match. Both use the same AP and precision near 50% recall, including ties. Precision here uses the highest threshold that retains at least half of the labeled positives. It is a summary of the ranking, not a threshold for deployment. Blank means differ by score scale and calibration, especially for signed contrast and balanced classifiers. Do not compare those means across score families as false-positive rates.

Check `crops_with_ink` and `crops_with_blanks`. The additional `crop_balanced_ap` gives each crop the same total weight, reducing the dominance of densely annotated regions. This is one weighted ranking, distinct from averaging separate AP values for each crop. It remains meaningful when individual crops contain only a single class. A large shift from site-weighted AP warrants inspection of the scribbles and sampling density. The neural report's ordinary AP should be compared with ordinary AP here.

Before looking at test results, record the preferred network, training recipe and comparison criterion. A sensible minimum for further investment is a validation AP improvement over every CPU control without sacrificing precision near 50% recall. Close results on sparse scribbles need more independent evidence. These scores do not establish readable letters, neighboring-sheet isolation or transfer to another object.

## Frozen comparison

```sh
python baselines.py paris96/manifest.jsonl --split test --freeze paris96-validation.json
```

The lock includes the full manifest digest, core source hashes, runtime versions, class counts and validation scores. The test command checks the lock, refits the fixed models on training sites only and requires an exact replay of the validation report before opening any test cube. Use the same environment for both calls. The lock is a reproducibility check. It cannot enforce a single inspection, prevent deliberate edits or freeze the neural checkpoints. Record checkpoint digests separately. Keep the test split sealed until all decisions are final.

The loader enforces Paris4 provenance, one pool scale, unique point IDs, disjoint 96³ cubes, a full-crop guard band across splits, unique resolved paths and file digests. It checks the loaded raw cube hashes for duplication, the single-center format, finite allowed index range, site counts and disjoint positive and blank labels. It rejects one-class evaluations. Repeated points rounded to the same voxel must already have been merged by paris.py. The manifest alone cannot independently establish source registration or rule out a connected scribble spanning multiple splits.

The offline tests use invented texture patterns with identical center brightness for both classes. Validation AP is 0.25 for raw intensity and 1.00 for both texture classifiers on this deliberately easy fixture. Other checks cover a missing test file during validation, invalid or duplicated indices, leaks, tampering, frozen replay and rotation invariance. These are software checks only.
