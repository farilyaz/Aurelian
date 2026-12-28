#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case ${1:-} in
 fetch)
    if [[ ! -d upstream ]]; then
      git clone https://github.com/colinrobinson-labs/scroll-audits.git upstream
      git -C upstream checkout --detach db465df24eaba9372f106f81aaba27579e13307c
    fi
    test "$(git -C upstream rev-parse HEAD)" = db465df24eaba9372f106f81aaba27579e13307c
    for v in 1 0; do
      (cd upstream && python -m tools.switchbench_kit fetch --corpus "results/switchbench_natural_v${v}_events.json" --out ../patches)
    done ;;
 score) python check.py ;;
 geometry) python cache.py && python fit.py && python evaluate.py && python build_demo.py forest ;;
 ct)
    : "${VCD_LIBRARY:?See GUIDE.md for vc_delta3d}"
    export DRIFT_SCRIPTS="$PWD/../scripts"
    python profiles.py && python ct_fit.py && python build_demo.py ct ;;
 *) echo "Usage: bash run.sh fetch|score|geometry|ct" >&2; exit 2 ;;
esac
