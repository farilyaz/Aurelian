# run bundle.py from one point on a published trace and compare: bgrun.py LISTFILE PREFIX ids
import json,sys,subprocess,os,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
L=json.load(open(sys.argv[1])); pre=sys.argv[2]; ids=[int(x) for x in sys.argv[3].split(',')]; AH=os.path.expanduser('~/.local/bin/aheno'); unit=lambda a:a/np.linalg.norm(a)
for i in ids:
    tf,r,c,s,v=L[i]; X=np.load(tf).astype(float); y,x=r+31,c+36; W=X[y-3:y+4,x-3:x+4]; p=X[y,x]; a=np.nanmean(np.gradient(W,axis=0),(0,1)); b=np.nanmean(np.gradient(W,axis=1),(0,1)); n=unit(np.cross(a,b)); f=lambda q:','.join('%.4f'%t for t in q); out=f'bg/{pre}{i}.npz'
    if not os.path.exists(out): subprocess.run([AH,'run',sys.executable,os.environ.get('TOOL','bundle.py'),f'{pre}{i}',v,s,f(p),f(n),f(a)]+os.environ.get('ROUNDS','').split(),check=False,stdout=open(f'bg/{pre}{i}.log','w'),stderr=subprocess.STDOUT)
    if not os.path.exists(out): print(i,s,'NO OUTPUT',flush=True); continue
    z=np.load(out); G,st=z['X'].astype(float),z['st']; 
    if (st>0).sum()<50: print(i,s,'nothing traced (no surface data here?)',flush=True); continue
    m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; yy,xx=np.meshgrid(np.linspace(0,X.shape[0]-1,X.shape[0]*3),np.linspace(0,X.shape[1]-1,X.shape[1]*3),indexing='ij'); T=np.stack([map_coordinates(X[...,k],[yy,xx],order=1) for k in range(3)],-1); T=T[np.isfinite(T).all(-1)]; sel=(st>0)&np.isfinite(m).all(-1); lo,hi=G[sel].min(0)-30,G[sel].max(0)+30; T=T[((T>lo)&(T<hi)).all(1)]; d,j=cKDTree(T).query(G[sel],distance_upper_bound=60); ok=np.isfinite(d); V=G[sel][ok]-T[j[ok]]; nd=np.abs((V*m[sel][ok]).sum(-1)); lat=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); u=lat<10; px={'PHerc1447':8.64e-4}.get(s,9.366e-4); print(i,s,'area %.1f cm2 (crest %.1f) | compared %d on same sheet %.3f off>8 %.3f'%((st>0).sum()*(20*px)**2,(st==1).sum()*(20*px)**2,u.sum(),(nd[u]<3).mean(),(nd[u]>8).mean()),flush=True)
