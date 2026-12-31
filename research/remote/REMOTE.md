# First remote run

Keep dataset payloads and weights on the remote host. No pod or storage account is created by these commands. Run in this directory with a Python 3.12 environment, matching PyTorch for the intended machine, and the packages in requirements-cpu.txt. The Zarr checks use the v2 API. Mount the public Vesuvius S3 bucket at /mnt/ct and the Hugging Face scrollprize/datasets bucket at /mnt/hf as read-only trees with on-demand chunk access. Use a bounded remote cache. Avoid full sync. A filesystem that substitutes zeroes for unavailable objects is unsuitable.

## 1. Verify before learning

The native shapes, scales and axis names in [renders.json](renders.json) were checked remotely through metadata on December 29. All five native pairs match in ZYX order with 28 slices at 9.362 µm. Use the actual array shape. A canvas_size field can store width first or height first. The agreement of shapes does not prove pixel alignment.

The pinned [Villa Python surface renderer](https://github.com/ScrollPrize/villa/blob/c82f1a99488f2143cff24b4feeeb8143bcfa3f22/vesuvius/src/vesuvius/tifxyz_label_transfer/self_render_tifxyz.py) maps pixel centers to stored-grid coordinates and uses a floor center in its annotation helper. The [C++ renderer](https://github.com/ScrollPrize/villa/blob/c82f1a99488f2143cff24b4feeeb8143bcfa3f22/volume-cartographer/apps/src/vc_render_tifxyz.cpp) centers a stack about (N−1)/2. [register.py](register.py) tests both possibilities, both directions of the normal and both registered meshes. Our interior cubic implementation discards incomplete 4×4 neighborhoods. It does not assume a particular historical renderer made the published data.

```sh
python prepare.py /mnt/ct pilot-report --segments w035
# Check pilot-report/w035.json before scaling
python prepare.py /mnt/ct reports
```

The report is derived without looking at ink. We draw from a deterministic 40×40 spatial partition. The first 200 valid profiles select the candidate by median correlation, another 200 verify it. Require a selection margin of 0.01, both medians ≥0.95, verification 10th percentile ≥0.80 and median absolute lag ≤1 voxel. Reject ambiguous, flat or missing evidence. The thresholds are engineering choices, unvalidated on real data. A failure calls for checking offsets, raster conventions, support and source versions. Never choose a mapping using final ink accuracy.

## 2. Build records on remote CPU

Supply one reviewed uint8 NPY mask per segment in review/, named w035.npy through w044.npy using only the five IDs listed in the inventory. Each mask is the native (height,width) canvas with 1 for a verified recto whose ±1 voxel slab stays on one winding and 0 everywhere else. Require explicit review of the blank-label convention and registration before using a mask. No review masks exist yet. The public supervision mask alone does not certify isolation from adjacent sheets.

```sh
python propose.py /mnt/ct /mnt/hf reports review --limit 32
python prepare.py /mnt/ct records --hf /mnt/hf --review review
```

The limit applies per segment. Proposal reads only reviewed support, mesh and supervision. It never chooses sites by ink value. It uses the test and validation areas first, then training areas. Within each split boxes cannot intersect. Across splits require an additional 96-voxel gap on at least one axis. The exporter recomputes the registration, checks the reviewed report digest, requires actual chunks and refuses conflicting labels. Positive bags put the nominal center in column zero. Every valid manifest row records mesh, source paths, coordinates, masks, provenance and digest. Inspect the positive and blank counts and input coverage before allocating GPU time. Sparse missing objects stop export even when a store intentionally elides empty chunks. Investigate before treating absences as blank.

## 3. Paired CPU smoke and validation

```sh
python train_ink.py records/manifest.jsonl center --mode center --steps 2 --device cpu
python train_ink.py records/manifest.jsonl slab --mode slab --steps 2 --device cpu
python compare.py records/manifest.jsonl center/best.pt slab/best.pt --freeze validation.json
```

Use new output directories for each trial. The two-step commands check mechanics. For the later authorized training run, measure steps per second on the specific card, reserve time for validation and checkpoint writes, then choose equal update counts. Use the same seed, physical splits and validation centers. The time cap is checked between steps and includes neither provider startup nor termination. Verify both runs reached the planned update count. The checkpoint step is the best preview step. Both methods select on center-only validation loss over the same seeded preview of up to 32 validation records. Compare full validation average precision and precision near 50% recall, plus mean response on confirmed blanks. The intensity control ranks centers by raw brightness. This does not evaluate readability or guarantee that nearby unlabeled sheets are free from bleed. Use --split test --freeze validation.json once after freezing the plan and settings. A second object is still needed to establish transfer.

## Recheck without scans

```sh
python test_registration.py
python test_pipeline.py
python test_remote.py
python test_infer.py
```

The temporary synthetic tests cover two center/sign cases, missing chunks, incorrect and ambiguous mappings, five invented segment trees through hashed training records, split guards, two optimizer steps across two modes, matched scoring and a Zarr inference round trip. They cannot verify mount performance, raw scan registration, ink signal, GPU throughput or legibility.
