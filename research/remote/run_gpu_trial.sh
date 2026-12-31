#!/usr/bin/env bash
# Start on the disposable GPU pod with a restricted SSH key for the staging host.
set -euo pipefail
[[ $# == 3 ]]
source_host=$1
key=$2
known_hosts=$3
stage=/workspace/trial
cd "$stage"
trap 'echo "GPU_TRIAL_FAILED line=$LINENO"' ERR
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
ssh_args=(-o BatchMode=yes -o ConnectTimeout=10 -o IdentitiesOnly=yes
          -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$known_hosts"
          -p 10165 -i "$key")
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
deadline=$(( $(date +%s) + 900 ))
until ssh "${ssh_args[@]}" "$source_host" ready; do
  (( $(date +%s) < deadline )) || { echo 'GPU_TRIAL_FAILED staging timeout'; exit 1; }
  sleep 15
done
ssh "${ssh_args[@]}" "$source_host" inputs | tar -xf -
manifest=papyrus-mixed-gpu/manifest.jsonl
printf '%s  %s\n' 0d396b5d51280632e17eefd20b072cec7af5951828345d6f4873c58c275e0e64 "$manifest" | sha256sum -c
python -u train_ink.py "$manifest" result --steps 8544 --minutes 15 --device cuda --mode center > train.log 2>&1
cp train.log result/train.log
cd result
sha256sum best.pt run.json train.log > SHA256SUMS
for attempt in 1 2 3; do
  if tar -cf - best.pt run.json train.log SHA256SUMS | ssh "${ssh_args[@]}" "$source_host" checkpoint; then
    echo GPU_EXPORT_DONE
    exit 0
  fi
  sleep 5
done
echo 'GPU_TRIAL_FAILED checkpoint export'
exit 1
