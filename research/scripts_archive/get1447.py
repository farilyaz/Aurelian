import json,io,os,numpy as np,tifffile
from render import get
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from concurrent.futures import ThreadPoolExecutor as TP
m=json.load(open('meta/all.json'))['samples']['PHerc1447']['segments']
def one(a):
    i,(k,g)=a; o=[(x['type'],(x.get('origins') or [{}])[0].get('path','')) for x in g['data']]; d=[p for t,p in o if t=='tifxyz-transformed' and '8.64um' in p][0]; q=[p for t,p in o if t=='ink-detection' and 'argus-v3' in p][0]; n=f'w1447/w{i:03d}.npy'
    if not os.path.exists(n):
        X=np.stack([tifffile.imread(io.BytesIO(get(d+c+'.tif'))) for c in 'zyx'],-1).astype('f4'); X[(X<=0).any(-1)]=np.nan; np.save(n,X)
    j=f'p1447/w{i:03d}.png'
    if not os.path.exists(j): im=Image.open(io.BytesIO(get(q))).convert('L'); im.save(j)
    X=np.load(n,mmap_mode='r'); a=np.asarray(Image.open(j)); return i,k,X.shape,a.shape,round(float((a[a>0]>153).mean()),3)
for r in TP(4).map(one,enumerate(sorted(m.items()))): print(*r,flush=True)
