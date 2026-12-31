# per-window slip analysis: bgan.py LIST PREFIX ids
import json,sys,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
L=json.load(open(sys.argv[1])); pre=sys.argv[2]
for i in map(int,sys.argv[3].split(',')):
    tf,r,c,s,v=L[i]; X=np.load(tf).astype(float); z=np.load(f'bg/{pre}{i}.npz'); G,st,cf,nw=z['X'].astype(float),z['st'],z['conf'],z['nw']
    yy,xx=np.meshgrid(np.linspace(0,X.shape[0]-1,X.shape[0]*3),np.linspace(0,X.shape[1]-1,X.shape[1]*3),indexing='ij'); T=np.stack([map_coordinates(X[...,k],[yy,xx],order=1) for k in range(3)],-1); T=T[np.isfinite(T).all(-1)]
    m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9
    sel=(st>0)&np.isfinite(m).all(-1); lo,hi=G[sel].min(0)-60,G[sel].max(0)+60; T=T[((T>lo)&(T<hi)).all(1)]
    d,j=cKDTree(T).query(G[sel],distance_upper_bound=60); ok=np.isfinite(d); V=np.zeros((len(d),3)); V[ok]=G[sel][ok]-T[j[ok]]; nd=(V*m[sel]).sum(-1); lat=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); nd[~ok|(lat>=10)]=np.nan
    S=np.full(st.shape,np.nan); S[sel]=nd; np.save(f'bg/{pre}{i}_sd.npy',S)
    k=np.isfinite(S); a=np.abs(S); print('==',i,s,'n',k.sum(),'hist |d| 0-1.5-3-5-8-12-20-60',np.histogram(a[k],[0,1.5,3,5,8,12,20,61])[0])
    for lo_,hi_ in((.4,.55),(.55,.7),(.7,.8),(.8,.9),(.9,1.01)):
        q=k&(cf>=lo_)&(cf<hi_); print('  conf %.2f-%.2f n %d good %.2f'%(lo_,hi_,q.sum(),(a[q]<3).mean() if q.any() else -1))
    for w in range(nw.max()+1):
        q=k&(nw==w)
        if q.sum()>20: print('  w%d n %d good %.2f med %.1f conf %.2f'%(w,q.sum(),(a[q]<3).mean(),np.median(S[q]),np.nanmedian(cf[q])),end=';')
    print()
