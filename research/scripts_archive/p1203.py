exec(open('ls.py').read().split('P=[(')[0])
import json
D=ls('PHerc1203/segments/raw/')[0]
def f(d):
    K=[k.split('/')[-1] for k,_ in ls(d)[1]]; m=json.loads(get(B+q.quote(d+'meta.json'))); return d.split('/')[-2],K,{k:m.get(k) for k in ('area_cm2','area_vx2','bbox','scale','volume','source')}
with ThreadPoolExecutor(8) as e: R=list(e.map(f,D))
for r in R: print(r[0],r[2])
print('ink files:',sum('ink' in k for r in R for k in r[1]))
z='PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/'; print(get(B+z+'0/.zarray').decode()[:400])
