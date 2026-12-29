# PHerc0139 w045 and w046 duplicate winding case

We tested the published `-t2` traces from volume 20250728140407 named in [Villa issue #3060](https://github.com/ScrollPrize/villa/issues/3060). The experiment anchors w045 and uses geometry-derived marks to propose trimming w046. The anchor choice is a test assumption. Contact between crushed sheets and an incorrect winding assignment can both produce overlap. A reviewer is still needed to establish which surface belongs to which winding.

![PHerc0139 flattened CT before and after proposed exclusions](flattened-before-after.png)

The two views use the same released w046 CT render, level 3, depth plane 14, and contrast. Burgundy marks proposed exclusions. Six absent chunks use the source array's documented zero fill. This is a mask on the published flattening. No new ink inference or new flattening enters either view.

| Measure | Before | After proposed mask |
| --- | ---: | ---: |
| w046 nodes within 4 voxels of w045 | 88,372 / 104,361 (84.7%) | 2,651 / 17,843 (14.9%) |
| w046 nodes farther than 8 voxels from w045 | 12,764 | 12,451 |
| Largest w046 grid component, nominal area | 38.44 cm² | 6.51 cm² |
| Largest connected w045+w046 UV union, nominal area | 38.367 cm² | 38.354 cm² |

The experiment removed 97.0% of the coincident nodes and retained 97.5% of the nodes farther than 8 voxels from w045. An affine UV mapping fit using nearby vertex pairs on alternating spatial blocks had a held-out 90th-percentile residual of 0.251 grid cells. The candidate union adds about **0.031 cm²** to w045 alone (38.323 cm²) and is **0.013 cm² smaller** than the uncorrected union. This demonstrates removal of redundant coverage. It does not establish a better physical join, a recovered gap or a larger useful flattened patch. The reported areas count occupied cells on the 20.5-voxel grid. They are approximations, independent of CT text or fiber quality.

![Geometry of the coincident nodes and proposed exclusions](before-after.png)

## Reproduce

On a Linux machine, install [the tool dependencies](../../tools/requirements.txt). Run these from the repository root. Both scripts fetch public assets directly. The first reads six coordinate TIFFs and the second reads those meshes and low-resolution surface-render chunks.

```sh
python tools/adjacent_winding.py output --variant t2
python tools/adjacent_winding_render.py output
```

The duplicate decision uses point-to-triangle distance to the w045 surface. It excludes degenerate and oversized triangles. The grid is sampled every 16 vertices to simulate duplicate marks at distance ≤4 and distinct marks at distance >8, then scored with the conservative editor and the experimental graph extension. The UV calculation is diagnostic. The scripts do not fuse meshes. [Coordinates, thresholds and asset hashes](result.json) · [Render settings](render.json) · [Data attribution and licenses](../../DATA.md)
