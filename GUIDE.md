# Working with PapyrusDrift

Start with the [installation and demo](README.md). The commands below assume you are in `tools/` with the virtual environment active. Use a fresh output directory for each edit.

## A review from start to finish

1. Open `review.html` in a browser. Each region is a proposed cut on **stress/0306B_f0.npz**. The viewer starts with simulated decisions. Nine XY slices span offsets from −20 to +20 voxels in steps of five. The white cross marks the checkpoint at offset zero. Toggle intersections to see the underlying CT.
2. Follow the intended winding from a recognizable point. Choose **Same sheet** to protect a point or **Different sheet** to mark a crossing. Use **Undecided** if the crop lacks context. Saving the CSV includes earlier votes and omits undecided rows. The overlay is a snapshot. Recompute it after changing votes.
3. Save as `reviewer.csv` in this directory. The following command computes a preview only.

```sh
python papyrusdrift.py stress/0306B_f0.npz preview --marks reviewer.csv --threshold .25 --preview
```

4. Review `preview/review.png`, `preview/regions.csv` and `preview/review.json`. Teal indicates retained regions, orange marks proposed cuts, green and magenta show keep and reject votes. Pay particular attention to **flagged_without_keep**. A connected component with only reject votes may lose its entire surface.
5. After inspection, export a new mesh.

```sh
python papyrusdrift.py stress/0306B_f0.npz revised --marks reviewer.csv --threshold .25
```

The output includes x.tif, y.tif, z.tif, meta.json and a review subdirectory. Invalid vertices have a coordinate sentinel of −1. The export does not interpolate holes or copy arbitrary source metadata. Supply the correct grid spacing with `--spacing` in voxels, default 20. The default rejection threshold is 0.10. We explicitly use 0.25 for a more conservative preview. Without marks the program runs a different, experimental bending filter that has not met our accuracy targets.

## Start with a blank grid

The second example, **new_review.html**, belongs to **rescue/PHerc0306B_0.npz**. Use that mesh with its CSV. To rebuild the blank viewer from the five saved locations, run

```sh
python checkpoints.py rescue/PHerc0306B_0.npz points
python viewer.py rescue/PHerc0306B_0.npz points new_stack demo.html
```

For your own data, the editor accepts a tifxyz directory or an NPZ with X shaped (rows, columns, 3) in ZYX voxel order, with NaN missing vertices. Checkpoint generation and viewer creation use NPZ meshes. A CSV has a header of `row,col,vote` and zero-based indices. Use −1 for keep and 1 for reject. Omit undecided points from editor input. The optional `followup_review.py` accepts 0 for abstentions as well, to count all prior requests. It proposes extra locations near the decision threshold.

## Optional networked tracing

The tracer and new CT extraction require the Vesuvius Challenge public S3 data and a compatible **vc_delta3d** decoder. Set `VCD_LIBRARY` to the absolute path of your native library exporting `vc_decompress`. The interface expects a compressed buffer, its byte count, a destination buffer and its capacity, returning 1 on success. Review [the loader](scripts/shard.py) before using a build. No native library is distributed here. Offline examples and rescoring do not use it.

```sh
export VCD_LIBRARY=/absolute/path/to/libvcd.dylib
TRACE_RIDGE=0 python trace_seed.py references/1.npz 45 209 PHerc0211 20250821151803 trace.npz --rotate-on-stall --patch-on-stall
python checkpoints.py trace.npz points2
```

Check the printed metadata for failure before continuing. The tracer uses the selected vertex, estimates orientation in a 7×7 neighborhood and grows against M7 predictions. If the result has fewer than 50 cells, optional rotation tries twelve orientations. If it still stalls, the patch option starts from at least seven connected prediction-supported points in a 5×5 neighborhood. It accepts only growth to at least 50 cells. A larger result can still jump. Check against the original CT.

To generate a review of new points, set the matching relative S3 scan path, including the trailing slash. This example fetches five locations from the **PHerc0306B** blank grid above, not the PHerc0211 trace.

```sh
SCAN=PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/
python section_stack.py points/regions.csv "$SCAN" fresh_stack --limit 5
python viewer.py rescue/PHerc0306B_0.npz points fresh_stack fresh.html
```

## Reproduce the comparisons

```sh
python verify.py
node test_viewer.cjs
node test_viewer.cjs new_review.html
```

The Python entry point runs 18 tests, regenerates the saved-mesh tables, checks the headline totals and verifies every retained coordinate in an example export. Node uses DOM doubles to check navigation, votes and CSV output. These are logic checks, not a browser rendering test. The original tests used Python 3.12 on macOS. Run without Python optimization.

The suite uses stored normal offsets for the seven seed pairs and twelve transfer windows. The patch comparisons rerun paired grid traversal. To repeat the online growth experiments, use a disposable copy with the relevant output NPZ files moved aside. Run `python patch_transfer.py` for the six starts, `python patch_trial.py` for the two pilot stalls, or `python transfer.py 0 1 2 3 4 5 6 7 8 9 10 11` for PHerc0139. These commands skip existing outputs. They can require significant network traffic. See [results](RESULTS.md) for limitations and [data](DATA.md) for identifiers.
