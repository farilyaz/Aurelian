#!/bin/zsh
while true; do k=$(ls -tr queue4 | head -1)
 if [ -z "$k" ]; then [ -f builder4.done ] && break; sleep 10; continue; fi
 env/v/bin/python ink3f.py ${k}s >> ink4.log 2>&1 && touch s4/$k.done || echo "FAILED $k" >> ink4.log
 rm -f queue4/$k st/$k.npy
done; echo ALLDONE >> ink4.log
