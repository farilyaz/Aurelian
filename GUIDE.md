# Run Aurelian

Use Python 3.12 from the repository root. The examples run offline on saved research derivatives.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
```

## Review a suspected sheet crossing

```sh
python tools/viewer.py tools/stress/0306B_f0.npz tools/example_stack list
python tools/viewer.py tools/stress/0306B_f0.npz tools/example_stack render 0 review.png --votes tools/example_marks.csv
python tools/viewer.py tools/stress/0306B_f0.npz tools/example_stack vote 0 keep review.csv --votes tools/example_marks.csv
python tools/aurelian.py tools/stress/0306B_f0.npz preview --marks review.csv --threshold .25 --preview
python tools/aurelian.py tools/stress/0306B_f0.npz revised --marks review.csv --threshold .25
```

The renderer shows nine XY slices at matched contrast, with cyan retained and amber proposed exclusions. Use `--raw` for CT alone. The bundled votes are simulated. To start unmarked, use the mesh `tools/rescue/PHerc0306B_0.npz` with `tools/new_stack` and leave out `--votes`. Use a new output CSV per revision. Every keep or reject updates the selected zero-based grid coordinate, and abstain removes that vote. Recheck the projection after each edit. The editor accepts tifxyz directories or NPZ meshes with an `X` array of ZYX voxel coordinates, and writes a new tifxyz directory. Supply the correct nominal grid spacing with `--spacing`. The inspection tool uses isotropic voxels and 20-voxel grid spacing.

## Inspect a gradual switch

```sh
python switchbench/replay.py --kind gradual --outcome miss --new
python switchbench/replay.py --kind gradual --outcome miss --new --index 0 --yaw 23 --pitch 30 --out gradual.png
```

An index is relative to the current filters. The replay contains all 213 scored events. It projects one saved local mesh and marks nearby reference switches and alarms. Use the linked benchmark tables for false-alarm rates across complete paths. [Benchmark and baselines](switchbench/README.md)

## Compare a local atlas

```sh
python tools/flatten.py uv-output tools/stress/0306B_f0.npz
```

The tool fits a local UV chart on the largest connected valid patch and writes both charts as NPZ in voxel units. The PNG visualizes incident edge distortion on a shared 0–25% color scale. Check face flips, diagonal distortion, and triangle areas before rendering. The fitted UV preserves the input vertices and does not certify a global embedding or the winding assignment.

To render both charts with real fibers, supply a registered NPZ with `X` in ZYX order and `gray` aligned to the same vertex grid. For the saved PHerc0139 figure, run the surface experiment on remote Linux, then convert its `w041-002.npz` tile using `research/surface/make_uv_input.py` with `PYTHONPATH=research/ink3d`. Run `python tools/warp_texture.py registered.npz side-by-side.png` to compare the same texture and scale. The rasterizer masks conflicting pixels where mapped triangles disagree.

## Trace a new patch

```sh
cd tools
export VCD_LIBRARY=/absolute/path/to/libvcd.dylib
TRACE_RIDGE=0 python trace_seed.py references/1.npz 45 209 PHerc0211 20250821151803 trace.npz --rotate-on-stall --patch-on-stall
python checkpoints.py trace.npz points
```

This step needs the public S3 data and a compatible native `vc_delta3d` decoder. The loader expects `vc_decompress` to return 1 on success. Geometry is sampled against M7 predictions. A restart is triggered below 50 grown cells. Growth and winding accuracy need separate checks. [Native loader](scripts/shard.py) · [Paired results](RESULTS.md)

## Verify

```sh
python tools/verify.py
```

The offline suite checks 18 unit tests, the paired saved-mesh tables, the headline totals, and every retained vertex in the bundled tifxyz export. The surface and raw 3D experiments use separate dependencies and manifests. [Research](RESEARCH.md)
