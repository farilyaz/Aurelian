# winlead.sh PLACE SHEET TAG y,x ...
A=$HOME/.local/bin/aheno; $A run env/v/bin/python winlead.py "$@" </dev/null
env/v/bin/python -c "
import json,sys
for s,v,o,n in json.load(open('gr/newct.json')):
    if s[5:]==sys.argv[1].split('_')[0]: print(o,n)" $1 | while read o n; do for f in A B C Am2 Ap2; do [ -e bg/$3_$f.npz ] || continue; $A run env/v/bin/python recon.py $3_$f $o $n </dev/null; $A run env/v/bin/python readpiece.py $3_${f}n $n </dev/null; done; done
