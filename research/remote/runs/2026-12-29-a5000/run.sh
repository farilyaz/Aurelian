#!/usr/bin/env bash
set -euo pipefail
cd /workspace/papyrus/submission/remote
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/workspace/papyrus-env/bin/python
M=/tmp/papyrus96/manifest.jsonl
R=/workspace/results
while [[ ! -f "$M" ]] || ! grep -q DEPS_DONE "$R/deps.log"; do
  kill -0 272 2>/dev/null || { [[ -f "$M" ]] || { tail -30 "$R/prep.log"; exit 1; }; }
  sleep 15
done
"$PY" ready.py --scratch /tmp --manifest "$M" > "$R/readiness.json"
"$PY" baselines.py "$M" --freeze "$R/controls-lock.json" > "$R/controls-val.json" &
baseline_pid=$!
"$PY" train_ink.py "$M" "$R/smoke" --mode rotate --steps 64 --minutes 10 --device cuda
"$PY" checkpoint_gate.py "$M" "$R/smoke/best.pt" > "$R/smoke-gate.json"
steps=$("$PY" -c 'import json; d=json.load(open("/workspace/results/smoke/run.json")); n=d["train_crops"]; print(max(n, min(8*n, int(d["updates_per_second"]*7200))))')
printf 'Updates per arm: %s\n' "$steps"
for mode in center rotate; do
  "$PY" train_ink.py "$M" "$R/$mode" --mode "$mode" --steps "$steps" --minutes 155 --device cuda
done
wait "$baseline_pid"
"$PY" compare.py "$M" "$R/center/best.pt" "$R/rotate/best.pt" --device cuda --freeze "$R/neural-lock.json" > "$R/neural-val.json"
choice=$("$PY" -c 'import json; print(json.load(open("/workspace/results/neural-lock.json"))["selected"])')
"$PY" checkpoint_gate.py "$M" "$R/$choice/best.pt" --freeze "$R/neural-lock.json" > "$R/selected-gate.json"
"$PY" compare.py "$M" "$R/center/best.pt" "$R/rotate/best.pt" --device cuda --split test --freeze "$R/neural-lock.json" > "$R/neural-test.json"
"$PY" baselines.py "$M" --split test --freeze "$R/controls-lock.json" > "$R/controls-test.json"
"$PY" ledger.py "$M" "$R/$choice/best.pt" "$R/ledger"
cp "$M" "$R/manifest.jsonl"
echo TRAINING_DONE
