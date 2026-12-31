from up import *
from shard import SVol
from scipy.ndimage import gaussian_filter
FZ='PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/'
class Stack:
    def __init__(s,k):
        s.k=k; s.F=np.load(f'st/{k}_F.npy'); s.N=np.load(f'st/{k}_N.npy'); s.M=np.load(f'st/{k}_map.npy',mmap_mode='r'); s.m=np.load(f'st/{k}_mask.npy'); s.D=s.M.shape[0]; s.half=s.D//2
    def surf(s,lev,sm=.8):
        """surface of flattened level `lev` as fine level-2 zyx control grid with step 8 voxels"""
        h=np.asarray(s.M[lev]); h=gaussian_filter(h,sm); H,W=h.shape; r=(np.arange(H)*4+1.5)/10; c=(np.arange(W)*4+1.5)/10; R,C=np.meshgrid(r,c,indexing='ij'); f=lambda A:np.stack([map_coordinates(A[...,i],[R,C],order=1,cval=np.nan) for i in range(3)],-1)
        G=f(s.F); N=f(s.N); N/=np.linalg.norm(N,axis=-1,keepdims=True); Z=G-(h-s.half)[...,None]*N; Z[~s.m|(h<1)|(h>s.D-2)]=np.nan; return Z
