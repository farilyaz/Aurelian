# truth-free check: sheets of one spot grown separately must not share a place. collide.py KEY : trims narrow necks, cuts places within 5 voxels of ANOTHER grown sheet, trims again -> gr/KEY_ii_c.npz
import sys,glob,numpy as np
from scipy.ndimage import distance_transform_edt as edt,label,binary_dilation
from scipy.spatial import cKDTree
def neck(good,s0,r=8):
    core=edt(np.pad(good,1))[1:-1,1:-1]>r; lb,n=label(core); ids=np.unique(lb[s0&core]); ids=ids[ids>0]
    if not len(ids): return np.zeros_like(good)
    b=max(ids,key=lambda t:(lb==t).sum()); return (edt(lb!=b)<=r)&good
if __name__=='__main__':
    k=sys.argv[1]; Z={f[-6:-4]:dict(np.load(f)) for f in sorted(glob.glob(f'gr/{k}_[0-9][0-9].npz'))}; T={}
    for i,z in Z.items(): z['g1']=neck(z['good'],z['start']); T[i]=cKDTree(z['X'][z['good']&(z['st']==1)].astype(float)) if (z['good']&(z['st']==1)).any() else None
    for i,z in Z.items():
        bad=np.zeros_like(z['good'])
        for j,t in T.items():
            if j==i or t is None: continue
            y,x=np.nonzero(z['g1']); d,_=t.query(z['X'][y,x].astype(float),distance_upper_bound=16); P=np.isfinite(d)
            if not P.any(): continue
            V=z['X'][y[P],x[P]]-t.data[_[P]]; m=np.cross(np.gradient(z['X'].astype(float),axis=0)[y[P],x[P]],np.gradient(z['X'].astype(float),axis=1)[y[P],x[P]]); m/=np.linalg.norm(m,axis=1,keepdims=True)+1e-9; nd=np.abs((V*m).sum(1)); q=nd<5; bad[y[P][q],x[P][q]]=True
        # a clash inside the start area of both sheets is left to the start check; elsewhere the clash and a margin go
        g2=z['g1']&~binary_dilation(bad,iterations=3); g2=neck(g2,z['start']); px=8.64e-4 if k[:4] in('1447',) else 9.362e-4; a=lambda g:(g&(z['st']==1)).sum()*(20*px)**2; print(k,i,'grown %.1f, necks cut %.1f, clashes %.2f of it, final %.1f cm2'%(a(z['good']),a(z['g1']),bad.sum()/max(z['g1'].sum(),1),a(g2))); np.savez_compressed(f'gr/{k}_{i}_c.npz',X=z['X'],st=z['st'],start=z['start'],good=g2)
