# re-read the PHerc0257 extension growths in the new scan, once the control is finished
while pgrep -f "[s]eq4.py 0 1 PHerc1447" >/dev/null; do sleep 30; done
env/v/bin/python -c "
import json
for s,v,o,n in json.load(open('gr/newct.json')):
    if s=='PHerc0257': print(o,n)" | while read o n; do for k in q0257_10CA q0257_10CB q0257_10CC; do ~/.local/bin/aheno run env/v/bin/python recon.py $k $o $n </dev/null; ~/.local/bin/aheno run env/v/bin/python readpiece.py ${k}n $n </dev/null; done; done
ls -la gi/P_q0257_10C?n.npz
