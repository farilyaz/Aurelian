from up import *
import glob,tifffile
j=json.loads(get('PHerc1203/representations/umbilicus/20250820131727-umbilicus-20260924035533.json')); print(str(j)[:300])
def pts(o):
    if isinstance(o,dict):
        if {'x','y','z'}<=set(o): return [(o['z'],o['y'],o['x'])]
        return [p for v in o.values() for p in pts(v)]
    if isinstance(o,list): return [p for v in o for p in pts(v)]
    return []
U=np.array(sorted(pts(j)),float); print(U.shape,U[:2],U[-2:]); np.save('umb.npy',U)
for d in sorted(glob.glob('m1203/*')):
    X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); Z,th,fl,q=upright(X,(18977,6844,6844)); c=np.stack([np.interp(Z[...,0],U[:,0],U[:,k]) for k in(1,2)],-1); r=Z[...,1:]-c; R=np.linalg.norm(r,axis=-1,keepdims=True); o=(normals(Z)[...,1:]*r/R).sum(-1); print(d[-9:],'outward vs true centre',round(float(np.nanmean(o)),2),'share',round(float((o[np.isfinite(o)]>0).mean()),2),'radius',round(float(np.nanmean(R))))
