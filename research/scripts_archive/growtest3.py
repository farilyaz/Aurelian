# grown sheets of PHerc1447 against the organisers' own traces: does it stay on the sheet it started on?
import numpy as np,glob,sys
from scipy.ndimage import label,map_coordinates
from scipy.spatial import cKDTree
W=[]
for f in sorted(glob.glob(sys.argv[2])):
    X=np.load(f); y,x=np.meshgrid(np.linspace(0,X.shape[0]-1,X.shape[0]*3),np.linspace(0,X.shape[1]-1,X.shape[1]*3),indexing='ij'); Z=np.stack([map_coordinates(X[...,i],[y,x],order=1) for i in range(3)],-1); W.append((f[-8:-4],Z[np.isfinite(Z).all(-1)]))
for f in sorted(glob.glob(f'gr/{sys.argv[1]}_[0-9][0-9]{sys.argv[3]}.npz')):
    z=np.load(f); X,st,s0=z['X'].astype(float),z['st'],z['start']; good=z['good']; px=8.64e-4 if '1447' in f else 9.366e-4; area=(good&(st==1)).sum()*(20*px)**2; st=np.where(good|((st==1)&s0),st,0); gy,gx=np.gradient(X,axis=0),np.gradient(X,axis=1); m=np.cross(gy,gx); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; out=[]
    for nm,T in W:
        lo,hi=np.nanmin(X[st>0],0)-20,np.nanmax(X[st>0],0)+20; T=T[((T>lo)&(T<hi)).all(1)]
        if len(T)<500: continue
        t=cKDTree(T); sel=(st==1)&np.isfinite(m).all(-1); d,j=t.query(X[sel],distance_upper_bound=60); ok=np.isfinite(d); V=X[sel][ok]-T[j[ok]]; nd=np.abs((V*m[sel][ok]).sum(-1)); lat=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); q=lat<10; ss=s0[sel][ok]
        if (ss&q).sum()<100: continue
        out.append(((nd[ss&q]<3).mean(),nm,int((~ss&q).sum()),float((nd[~ss&q]<3).mean()) if (~ss&q).sum() else np.nan,float((nd[~ss&q]>8).mean()) if (~ss&q).sum() else np.nan))
    out.sort(reverse=True); print(f[-10:-4],'area in one piece %.1f cm2'%area,'| starts on',out[0][1] if out else None,'start agreement %.2f, new cells compared %d, on same sheet %.3f, off by >8 voxels %.3f'%(out[0][0],*out[0][2:]) if out else '')
