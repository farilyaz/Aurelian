cd /private/tmp/claude-501/s/203288816094/scratchpad/scroll
while pgrep -f "MacOS/Python sweep.py|order.sh" >/dev/null; do sleep 4; done
env/v/bin/python sweep.py B2 5 > sw/B2.log 2>&1
