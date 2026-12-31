cd /private/tmp/claude-501/s/203288816094/scratchpad/scroll
until grep -q "^done" st/C1.log; do pgrep -f ctlstack.py >/dev/null || break; sleep 4; done
env/v/bin/python flatf.py C1 > st/C1.flat.log 2>&1
while pgrep -f "MacOS/Python sweep.py" >/dev/null; do sleep 4; done
env/v/bin/python sweep.py C1 5 > sw/C1.log 2>&1
env/v/bin/python sweep.py B1 5 > sw/B1.log 2>&1
