import numpy as np
from scipy.ndimage import map_coordinates
def P(k):
    Sh=np.load(f'st/{k}_sh.npy'); F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); D=np.load(f'st/{k}_map.npy',mmap_mode='r').shape[0]; n,h,w=Sh.shape; C=np.meshgrid((np.arange(h)*8+3.5)/20,(np.arange(w)*8+3.5)/20,indexing='ij'); g=lambda A:np.stack([map_coordinates(A[...,i],C,order=1,mode='nearest') for i in range(3)],-1); m=g(N); m/=np.linalg.norm(m,axis=-1,keepdims=True); sv=np.load(f'st/{k[:-1]}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); Y,X=np.mgrid[:h,:w]; u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in Sh])&mk; d=np.diff(Sh,axis=0)>=6; u[1:]&=d; u[:-1]&=d; return g(F)[None]-(Sh-D//2)[...,None]*m[None],u
