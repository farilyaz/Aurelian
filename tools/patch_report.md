# Restarting from a known patch

These two sites were selected because both the original center and rotation attempts stalled. The restart uses up to 25 known points at roughly 20 voxel spacing, checked against M7. It uses the original round limits of 100 and 80 respectively. The baseline results remain unchanged.

| Site | Supported start | Final | Scored | Near | Far | Triangle near | Triangle far |
|---|---:|---:|---:|---:|---:|---:|---:|
| [g0](patch_trials/g0.npz) | 21 | 3,334 | 3,228 | 2,675 | 300 | 2,753 | 218 |
| [w031](patch_trials/w031.npz) | 23 | 147 | 97 | 73 | 5 | 81 | 4 |

The final count includes supplied points. Scoring excludes the central 7×7 trace cells and matches within four grid steps of the seed on both reference axes. Saved S arrays have the first exclusion only. Near means under 3 voxels and far means over 8. Both distance methods use the same reference, which also supplied the starting geometry. This measures extension from a known patch. It cannot establish physical sheet identity or independent recovery from one point.
