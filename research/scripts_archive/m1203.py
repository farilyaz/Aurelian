exec(open('ls.py').read().split('P=[(')[0])
import os,json
os.makedirs('m1203',exist_ok=True)
J=[k for d in ls('PHerc1203/segments/raw/')[0] for k,_ in ls(d)[1] if k.split('/')[-1] in('x.tif','y.tif','z.tif','meta.json')]
def f(k):
    p='m1203/'+k.split('/')[-2]; os.makedirs(p,exist_ok=True); open(p+'/'+k.split('/')[-1],'wb').write(get(B+q.quote(k)))
with ThreadPoolExecutor(12) as e: list(e.map(f,J))
print(len(J)); print(open('m1203/auto_grown_20251005230830031/meta.json').read()[:1500])
for z in ('20250820131727-9.362um-1.2m-113keV-masked','20260319130212-2.403um-0.2m-77keV-masked'):
    a=json.loads(get(B+f'PHerc1203/volumes/{z}.zarr/0/.zarray')); print(z,a['shape'],a['chunks'],a['compressor'],a['dimension_separator'])
