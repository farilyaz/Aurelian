import json,io,numpy as np,tifffile
from render import get
from concurrent.futures import ThreadPoolExecutor as TP
import os
def g(w):
    n,d=w; f=f"w139/{n.split('-')[1].split('_')[0]}.npy"
    if not os.path.exists(f): X=np.stack([tifffile.imread(io.BytesIO(get(d+c+'.tif'))) for c in 'zyx'],-1).astype('f4'); X[(X<=0).any(-1)]=np.nan; np.save(f,X)
    return f,np.load(f,mmap_mode='r').shape
for r in TP(6).map(g,json.load(open('w139.json'))): print(*r)
