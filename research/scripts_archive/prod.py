from up import *
import glob,tifffile,os
from pathlib import Path
os.makedirs('r1203',exist_ok=True); os.makedirs('o1203',exist_ok=True)
V=Vol('PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/')
A=[]
for d in glob.glob('m1203/*'): X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); A.append((-int((X>0).all(-1).sum()),d.split('_')[-1],X))
for n,k,X in sorted(A,key=lambda a:a[:2]):
    if os.path.exists(f'o1203/{k}.npz') or os.path.exists(f'r1203/{k}.ok'): continue
    while len(glob.glob('r1203/*.ok'))>=3: time.sleep(3)
    t=time.time(); V.got=0; Z,th,fl,q=upright(X,V.shape); s=rend(V,Z,f'r1203/{k}.npy'); Path(f'r1203/{k}.ok').touch(); print(k,s,'turned',th,'flipped',fl,'outward',q,'chunks',V.got,'s',round(time.time()-t),flush=True)
Path('r1203/DONE').touch()
