#!/bin/zsh
cd /private/tmp/claude-501/s/203288816094/scratchpad/scroll; mkdir -p queue
while true; do k=$(ls -tr queue | head -1)
  if [ -z "$k" ]; then [ -f builder.done ] && break; sleep 10; continue; fi
  env/v/bin/python sweep.py $k 5 > sa/$k.log 2>&1 && touch sa/$k.done; rm -f queue/$k st/$k.npy
done; touch sweeper.done
