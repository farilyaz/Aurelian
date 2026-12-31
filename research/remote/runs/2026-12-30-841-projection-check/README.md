# PHerc0841 render-consistency check

The supplied `w00_max_22_42` image is exactly equal to the maximum of native CT depth indices 22 through 41 at three fixed locations. All **196,608** compared pixels match exactly. This establishes the supplied projection's numerical relationship to the bundled CT in those regions.

| Native origin y,x | Compared pixels | Exact fraction for CT[22:42] | Mean absolute error |
| --- | ---: | ---: | ---: |
| 11776,10240 | 65,536 | 100% | 0 |
| 9728,13312 | 65,536 | 100% | 0 |
| 7168,13824 | 65,536 | 100% | 0 |

The alternative interpretation including index 42 introduces differences. Its exact fractions are 89.46%, 94.88% and 86.65%. This confirms that the filename's upper depth endpoint is exclusive in the tested regions.

![CT center plane, recomputed maximum, supplied maximum and absolute difference](comparison.png)

The check uses identical native array coordinates, with 256 × 256 crops at previously examined locations. Native slab and supplied-image hashes are retained. Both array shapes are checked before access. The read cap is 64 MiB, and data remain on the existing remote CPU host. Only the report, metadata and comparison image were collected locally.

This resolves the relationship between these render assets at the sampled coordinates. It does not independently verify every ink annotation, the physical voxel size, the conflicting volume name in mesh metadata, recto identity or readable text. The earlier negative transfer results retain those broader limitations.

[Per-crop measurements and hashes](report.json) · [Source metadata](source-metadata.json)

```sh
python verify_841_projection.py fresh-output-directory
```
