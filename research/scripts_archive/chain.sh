#!/bin/zsh
# usage: chain.sh key  : waits for stack, flattens, waits for any running sweep, sweeps
cd /private/tmp/claude-501/s/203288816094/scratchpad/scroll; k=$1
until grep -q "^done" st/$k.log; do pgrep -f "stacks.py .* $k |ctlstack.py" >/dev/null || { grep -q "^done" st/$k.log || exit 1; }; sleep 5; done
env/v/bin/python flatf.py $k > st/$k.flat.log 2>&1 || exit 2
while pgrep -f "MacOS/Python sweep.py" >/dev/null; do sleep 5; done
env/v/bin/python sweep.py $k 5 > sw/$k.log 2>&1
