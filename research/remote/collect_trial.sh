#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 && $# != 6 ]]; then
  echo 'Usage: collect_trial.sh PRIVATE_REPO SSH_CONFIG SSH_ALIAS REMOTE_ROOT WAIT_SECONDS [RUN_NAME]' >&2
  exit 2
fi
repo=$1
config=$2
host=$3
remote_root=$4
wait_seconds=$5
[[ "$remote_root" =~ ^/[a-zA-Z0-9_/-]+$ && "$wait_seconds" =~ ^[0-9]+$ ]]
run_name=${6:-2026-12-29-mixed-result}
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
dest=submission/remote/runs/$run_name
deadline=$(( $(date +%s) + wait_seconds ))
ssh_opts=(-F "$config" -o BatchMode=yes -o ConnectTimeout=10)
while ! ssh "${ssh_opts[@]}" "$host" "test -s $remote_root/closed/SHA256SUMS"; do
  (( $(date +%s) < deadline )) || { echo 'No closed result before collection cutoff' >&2; exit 1; }
  sleep 45
done

pending=$(mktemp -d "${TMPDIR:-/tmp}/papyrus-collection.XXXXXX")
worktree=$pending/worktree
cleanup() {
  if [[ -d "$worktree" ]]; then git -C "$repo" worktree remove --force "$worktree"; fi
  rm -r "$pending"
}
trap cleanup EXIT
bundle="$HOME/Library/Caches/papyrus-mixed-trial/$run_name"
mkdir -p "$bundle"
ssh "${ssh_opts[@]}" "$host" "cd $remote_root/closed && tar -cf - -- run.json best.pt frozen.json result.json train.log SHA256SUMS" | tar -xf - -C "$bundle"
(cd "$bundle" && shasum -a 256 -c SHA256SUMS)
python3 "$repo/submission/remote/close_trial.py" "$bundle"

# Verify the destination before adding checkpoint artifacts. The worktree keeps
# the user's open checkout and any local edits out of this automated commit.
[[ $(gh repo view farilyaz/HerculaneumScrolls --json visibility --jq .visibility) == PRIVATE ]]
remote=$(git -C "$repo" remote get-url --push origin)
[[ "$remote" == https://github.com/farilyaz/HerculaneumScrolls.git ]]
git -C "$repo" fetch origin main
git -C "$repo" worktree add --detach "$worktree" origin/main
mkdir "$worktree/$dest"
cp "$bundle"/* "$worktree/$dest/"
git -C "$worktree" add -- "$dest"
git -C "$worktree" commit -m 'Record the frozen PHerc1667 cross-scroll evaluation'
if ! git -C "$worktree" push origin HEAD:main; then
  git -C "$worktree" fetch origin main
  git -C "$worktree" rebase origin/main
  git -C "$worktree" push origin HEAD:main
fi
git -C "$worktree" rev-parse HEAD
