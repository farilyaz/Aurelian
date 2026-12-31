# Remote CPU handoff • December 29, 2026

**Hold the $5 credit.** The code and offline tests are ready for a private CPU trial. No remote host has been provisioned, no training data staged, no real weights produced and no paid compute authorized. Do not use this Mac for data preparation. This guide assumes an existing Linux machine with space and no billable provisioning. Keep private outputs outside the checkout.

## 1. Start without scans

Use a clean private checkout of this revision, then work in submission/remote. Record the commit, lock checksum, hardware, available disk and RAM. Follow [CPU_ENV.md](CPU_ENV.md) to create an isolated x86-64 Linux CPython 3.12 environment with the CPU-only hash lock. Installation and native imports on that system are unverified. The following checks run offline and require no bucket credentials.

```sh
set -eu
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
git rev-parse HEAD
sha256sum cpu-linux.lock
df -h /scratch
free -h
python ready.py --scratch /scratch
for suite in test_audit test_paris test_baselines test_infer test_stream test_panel test_transfer
do
  python "$suite.py"
done
python ./five.py --table
```

Stop on any failure. The test fixtures are invented and temporary. test_stream checks exact float32 accumulation, a hook-based convolution count, batch sensitivity, quantization, invalid budgets and a real Zarr round trip. test_panel checks region bounds, metadata, missing input/output chunks, constant data and inconsistent checkpoint IDs using synthetic stores. None of this measures ink detection performance.

## 2. Plan occupancy before moving CT

On the remote machine only, run the label-only planners. They read the released annotation file, check its pinned SHA-256, schema and counts, and report resource needs. The plan commands do not retrieve scan chunks. Store stdout in a private run directory.

```sh
RUN=$(mktemp -d /scratch/paris-preflight.XXXXXXXX)
python paris.py "$RUN/p96" --pool 2 > "$RUN/p96-plan.json"
python paris.py "$RUN/p48" --pool 1 > "$RUN/p48-plan.json"
cat "$RUN/p96-plan.json" "$RUN/p48-plan.json"
```

Check that linked purges, boundary losses, conflicting locations and retained points account for 9,627 original points. Same-label merges occur within the retained count. Each split needs both classes. Flag fewer than five occupied crops supporting a class, more than 25% of sites in one crop or more than 40% near crop faces. These are caution thresholds, not competition rules. Do not shop for a split based on accuracy. Prefer the pooled trial for target scale only if it retains enough supervision. A 4.8 µm result does not validate the 9.6 µm path.

Review disk_plan.required_free, CT bytes, cube allowance, bandwidth charges and destination space. Allow separate capacity for checkpoints, environments and any later inference outputs. If even preparation costs money, stop before moving data. A cap below the plan aborts the transfer. Eight GiB below is only an example.

```sh
python paris.py "$RUN/p96" --pool 2 --max-gib 8
# For a failed staging run only, use the remaining approved cap
# python paris.py "$RUN/p96" --pool 2 --resume --max-gib 8
M="$RUN/p96/manifest.jsonl"
python ready.py --scratch /scratch --manifest "$M" > "$RUN/audit.json"
cat "$RUN/audit.json"
```

The exporter verifies the original label hash and checks the Zarr descriptor against source-pins.json before downloading chunks. Chunk hashes identify bytes read and detect subsequent corruption. Descriptor hashes do not authenticate every upstream voxel. Keep the private chunk cache and its checksums for reproducibility. ready.py verifies physical separation, labels, digests and the plan. Exit 2 requires manual review. Repeated invocation caps do not cap cumulative bytes across interruptions. The [audit](AUDIT.md) details eligibility and licensing.

## 3. Smoke-test real records and compare CPU controls

```sh
python baselines.py "$M" --freeze "$RUN/controls.json" > "$RUN/controls-val.json"
python train_ink.py "$M" "$RUN/smoke" --mode center --steps 2 --minutes 5 --device cpu
python checkpoint_gate.py "$M" "$RUN/smoke/best.pt" > "$RUN/smoke-export.json"
cat "$RUN/smoke-export.json"
```

The gate repeats the data audit and checks run completion, finite weights, manifest identity, tensor compatibility, nonconstant finite probabilities and streamed versus reference parity on one training crop. Two optimizer updates are a mechanical check only. If a real checkpoint fails parity, inspect it before continuing. Keep test labels out of model selection. Check whether intensity, local contrast or the fixed tree control already explains the validation signal, whether multiple crops contribute, and whether any apparent win disappears under crop-balanced scoring. No GPU before an interpretable validation report, credible labels, working restore and a separate spending decision.

## 4. Future training and export gate

If separately approved, use a separate CUDA-compatible environment. Do not install the CPU lock into it. Transfer only plan.json, manifest.jsonl and cube records, then verify the same hashes on the destination. The [trial design](PARIS.md) describes measuring actual rates, budgeting two equal runs and keeping $1 in reserve. No available speed or rental rate is assumed. Avoid starting the paid clock before data and software are staged. An external stop mechanism is required for this proposed budget discipline.

On the remote CPU host after both completed runs have been returned, preserve each run.json beside its best.pt. Freeze once and run the checks against the selected checkpoint. If a lock already exists, do not repeat the freeze step. The lock binds code, weights, manifest and run logs.

```sh
python compare.py "$M" "$RUN/base/best.pt" "$RUN/rot/best.pt" --freeze "$RUN/neural.json" > "$RUN/validation.json"
CHOICE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$RUN/neural.json")
case "$CHOICE" in
  center) CHECKPOINT="$RUN/base/best.pt" ;;
  rotate) CHECKPOINT="$RUN/rot/best.pt" ;;
  *) exit 1 ;;
esac
python checkpoint_gate.py "$M" "$CHECKPOINT" --freeze "$RUN/neural.json" > "$RUN/export.json"
EXPECTED=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["weights_sha256"])' "$RUN/export.json")
python ledger.py "$M" "$CHECKPOINT" "$RUN/ledger"
```

Keep the locked report, checkpoint hash and ledger. Only after freezing the experiment should the single-use test and independent transfer protocol in AUDIT.md run. Do not claim progress from training loss or a selected validation slice. No repeated attempts on the same test labels.

## 5. Reproducible evaluation gates

First show a credible independent-object result. Read [STREAMING.md](STREAMING.md) for the predeclared coordinates and limitations. No test volumes are needed for the following plans.

```sh
python panel_runner.py /mnt/ct "$CHECKPOINT" "$RUN/probe"
python five.py --stage strip
```

Only if real remote inputs, allowance and checkpoint checks are available, use an approved read-only mount for the fixed five-object probe. The command below is CPU-only. It must not be used to start a rental.

```sh
python panel_runner.py /mnt/ct "$CHECKPOINT" "$RUN/probe" --checkpoint-sha256 "$EXPECTED" --execute
python five.py --verify "$RUN/probe" --checkpoint "$CHECKPOINT"
python inspect_panel.py /mnt/ct "$CHECKPOINT" "$RUN/probe" > "$RUN/occupancy.json"
```

The final inspection rereads the probe input extent and payloads. Budget up to two passes over the 608 MiB of unique source chunks plus output reads, in addition to the runner estimate. It records local SHA-256 hashes for audit, CT nonzero fractions and dispersion, output percentiles and hashes. Exit 2 means a constant region. This is an occupancy and integrity check only. Check actual elapsed time and disk before considering the larger strip run. Do not adjust the model to individual scrolls. No automatic strip expansion, submission or public release is included.
