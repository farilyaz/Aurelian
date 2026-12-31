import sys; sys.path.insert(0,'.')
exec(open('ls.py').read().split('P=[(')[0])
import os
J=[]
for s in ls('PHerc0800/segments/')[0]:
    J+=[(k,'ink') for k,n in ls(s+'ink-detection/')[1] if k.endswith('.tif')]
c='PHerc0139/segments/20260112000000-w043_2026011217/ink-detection/'; K=ls(c)[1]; print('control files',[(k.split('/')[-1][-95:],int(n)//1000) for k,n in K])
J+=[(k,'ctl') for k,n in K if k.endswith('.tif') and '9.362um' in k and int(n)<2e7]
def f(a):
    o=f"{a[1]}/{a[0].split('/')[-1]}"
    if not os.path.exists(o): open(o,'wb').write(get(B+q.quote(a[0])))
    return o,os.path.getsize(o)
with ThreadPoolExecutor(8) as e: [print(*x) for x in e.map(f,J)]
