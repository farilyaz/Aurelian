# hunt.sh SEED K : all 16 scrolls, one job at a time
for i in $(seq 0 15); do
  ~/.local/bin/aheno run env/v/bin/python hunt.py $i $2 $1
  env/v/bin/python -c "
import json,glob
s,v,c=json.load(open('gr/eligible.json'))[$i]
for f in sorted(glob.glob(f'bg/q{s[5:]}_$1?.npz')): print(f[3:-4],c)" | while read n c; do [ -e gi/P_$n.npz ] || ~/.local/bin/aheno run env/v/bin/python readpiece.py $n $c < /dev/null; done
done
