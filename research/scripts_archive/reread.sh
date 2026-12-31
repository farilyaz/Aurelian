# re-read grown pieces in the new reconstruction: reread.sh SEED
env/v/bin/python -c "
import json,glob
for s,v,o,n in json.load(open('gr/newct.json')):
    for f in sorted(glob.glob(f'bg/q{s[5:]}_$1[0-9].npz')): print(f[3:-4],o,n)" | while read k o n; do [ -e gi/P_${k}n.npz ] && continue; ~/.local/bin/aheno run env/v/bin/python recon.py $k $o $n </dev/null && ~/.local/bin/aheno run env/v/bin/python readpiece.py ${k}n $n </dev/null; done
