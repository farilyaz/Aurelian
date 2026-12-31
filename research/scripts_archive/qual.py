import numpy as np,glob,json
from scipy.ndimage import map_coordinates,label
from scipy.spatial import cKDTree
from join0 import P
Q=[]
for k,g in(('1447_0Ns','w1447/w*.npy'),('0841_0Ns','w841/w*.npy')):
    W=[]
    for f in sorted(glob.glob(g)):
        X=np.load(f); y,x=np.meshgrid(np.linspace(0,X.shape[0]-1,X.shape[0]*3),np.linspace(0,X.shape[1]-1,X.shape[1]*3),indexing='ij'); Z=np.stack([map_coordinates(X[...,i],[y,x],order=1) for i in range(3)],-1); W.append((f[-8:-4],Z[np.isfinite(Z).all(-1)]))
    p,u=P(k); h,w=u.shape[1:]; ri=(np.arange(2,int(h*8/20)-1)*20-3.5)/8; ci=(np.arange(2,int(w*8/20)-1)*20-3.5)/8; C=np.meshgrid(ri,ci,indexing='ij')
    for i in range(len(p)):
        X=np.stack([map_coordinates(p[i][...,a],C,order=1) for a in range(3)],-1); o=map_coordinates(u[i].astype('f4'),C,order=1)>.99; L,n=label(o)
        if not n: continue
        o=L==1+int(np.argmax([(L==j+1).sum() for j in range(n)])); m=np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; best=(0,'',0)
        for nm,T in W:
            T=T[((T>X[o].min(0)-30)&(T<X[o].max(0)+30)).all(1)]
            if len(T)<300: continue
            d,j=cKDTree(T).query(X[o],distance_upper_bound=60); q=np.isfinite(d); V=X[o][q]-T[j[q]]; nd=np.abs((V*m[o][q]).sum(-1)); l=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0))<10
            if l.sum()>=100: best=max(best,(float((nd[l]<3).mean()),nm,int(l.sum())))
        tune=k[:4]=='1447' and i in(7,9,11); ok=o.sum()>=1500 and best[0]>=.9 and not tune; print(k,i,'start cells',o.sum(),'best trace',best[1],'agreement %.2f on %d'%(best[0],best[2]),'TUNING' if tune else 'QUALIFIES' if ok else ''); 
        if ok: Q.append((k,i))
json.dump(Q,open('gr/qual.json','w')); print(len(Q))
