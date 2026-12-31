import json,glob,os,numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
A=[];n95=n4=v=0
for i,(tf,r,c,s,vid) in enumerate(json.load(open('gr/trtests.json'))):
    g=f'gr/tr{i:02d}_00.npz'
    if not os.path.exists(g): print(i,s,'no result'); continue
    z=np.load(g); X,st,s0,good=z['X'].astype(float),z['st'],z['start'],z['good']; px=8.64e-4 if s in('PHerc0306B','PHerc1447') else 9.362e-4; k=good&(st==1); area=k.sum()*(20*px)**2; T=np.load(tf); y,x=np.meshgrid(np.linspace(0,T.shape[0]-1,T.shape[0]*3),np.linspace(0,T.shape[1]-1,T.shape[1]*3),indexing='ij'); T=np.stack([map_coordinates(T[...,q],[y,x],order=1) for q in range(3)],-1); T=T[np.isfinite(T).all(-1)]
    m=np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; sel=k&~s0&np.isfinite(m).all(-1)
    if not sel.any(): print(i,s,'did not grow'); continue
    d,j=cKDTree(T).query(X[sel],distance_upper_bound=60); q=np.isfinite(d); V=X[sel][q]-T[j[q]]; nd=np.abs((V*m[sel][q]).sum(-1)); l=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0))<10; nd=nd[l]; ok=len(nd)>=1000; a=(nd<3).mean() if len(nd) else np.nan; print(i,s,os.path.basename(tf)[:-4],'kept %.1f cm2, new cells compared %d, on same sheet %.3f, off by >8 voxels %.3f'%(area,len(nd),a,(nd>8).mean() if len(nd) else np.nan),'' if ok else 'TOO FEW TO COUNT')
    if ok: v+=1; n95+=a>=.95; n4+=area>=4; A.append(nd)
if A: A=np.concatenate(A); print('valid',v,'| at least 0.95:',n95,'| at least 4 cm2:',n4,'| pooled on same sheet %.3f, off by >8 %.3f'%((A<3).mean(),(A>8).mean()))
