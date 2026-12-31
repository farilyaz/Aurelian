#!/bin/zsh
# builder: seeds + stacks for every sample, in order; waits when more than 2 stacks are queued
cd /private/tmp/claude-501/s/203288816094/scratchpad/scroll; mkdir -p queue
for s in PHerc0175A PHerc1203 PHerc0826 PHerc0813 PHerc0191 PHerc0800 PHerc1545 PHerc0125 PHerc0257 PHerc0483B PHerc0175B PHerc0483A PHerc0490A PHerc0490B PHerc1218 PHerc0268; do
  [ -f seeds_$s.json ] || env/v/bin/python seeds.py $s .35 .5 .65 > seeds_$s.log 2>&1 || continue
  for i in 0 1 2 3; do k=${s#PHerc}_$i
    while [ $(ls queue | wc -l) -gt 1 ]; do sleep 10; done
    [ -f sa/$k.done ] && continue
    grep -q '^done' st/$k.log 2>/dev/null && [ -f st/$k.npy ] || env/v/bin/python auto.py $s $i > st/$k.log 2>&1 && env/v/bin/python flatf.py $k > st/$k.flat.log 2>&1 && touch queue/$k
  done
done; touch builder.done
