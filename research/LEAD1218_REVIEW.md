# Saved PHerc1218 lead geometry review

The prior log left PHerc1218 place 1, sheet 7 unconfirmed after three growths and depth shifts were traced. The original confirmation rule required at least two growths to reproduce the sheet with 95% of shared cells within three voxels, followed by recurrence of the marks, depth persistence and an extension test.

The geometry portion can be checked from the saved arrays without downloading CT or model weights. We reproduced the calculation in the original `scripts/winlead.py`, using reference-surface nearest neighbors within 12 voxels and normal-projected off-sheet distance below three voxels.

| Growth | Retained cells | Shared cells | Shared fraction within 3 voxels |
| --- | ---: | ---: | ---: |
| A | 4,545 | 1,741 | 66.40% |
| B | 3,454 | 537 | 71.88% |
| C | 4,927 | 1,607 | 77.22% |

Zero of three growths meet the 95% geometric threshold. The lead therefore fails this saved-reference confirmation step and cannot be promoted as confirmed text under the original rule. This is an agreement test against an algorithmic reference surface. It does not establish physical absence of text, independent winding identity or failure of every possible reconstruction.

Mark recurrence, depth persistence and the requested extension have not been verified by this computation. The original image and all saved growths remain preserved.

[Exact results and input hashes](lead1218_geometry.json) · [Reproduction script](validate_1218_geometry.py)

```sh
python submission/validate_1218_geometry.py validation/lead1218 submission/lead1218_geometry.json
```
