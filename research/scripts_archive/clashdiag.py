# do clashes land on real errors? (tuning sheets with a trace)
import numpy as np,glob
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from collide import neck
for i,w in(('07','w011'),('09','w014'),('11','w015')):
    z=np.load(f'gr/1447_0Ns_{i}.npz'); c=np.load(f'gr/1447_0Ns_{i}_c.npz')['good']; X=z['X'].astype(float); g0=z['good']; g1=neck(g0,z['start']); T=np.load(f'w1447/{w}.npy'); y,x=np.meshgrid(np.linspace(0,T.shape[0]-1,T.shape[0]*3),np.linspace(0,T.shape[1]-1,T.shape[1]*3),indexing='ij'); T=np.stack([map_coordinates(T[...,q],[y,x],order=1) for q in range(3)],-1); T=T[np.isfinite(T).all(-1)]
    m=np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; s=g0&(z['st']==1)&np.isfinite(m).all(-1); d,j=cKDTree(T).query(X[s],distance_upper_bound=60); q=np.isfinite(d); V=np.full((len(d),3),np.nan); V[q]=X[s][q]-T[j[q]]; nd=np.abs((V*m[s]).sum(-1)); l=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0))<10; nd[~l]=np.nan; E=np.full(g0.shape,np.nan); E[s]=nd
    f=lambda g:(np.isfinite(E)&g&~z['start']); r=lambda g:'%5d cells, on sheet %.3f, off >8 %.3f'%(f(g).sum(),(E[f(g)]<3).mean(),(E[f(g)]>8).mean()) if f(g).any() else 'none'
    print(i,'grown',r(g0),'| necks cut',r(g1),'| final',r(c),'| cut by clash',r(g1&~c))
