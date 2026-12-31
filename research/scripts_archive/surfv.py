# sample the public m7 surface prediction on the stack grid at 1/8 lateral resolution: surfv.py KEY VOLID SAMPLE
import sys,time,numpy as np; from shard import *; from scipy.ndimage import map_coordinates
k,vid,s=sys.argv[1:4]; p=f'{s}/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/'
F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); D,h,w=np.load(f'st/{k}_map.npy',mmap_mode='r').shape; half=D//2; V=SVol(p,lvl=0,cap=1500,n=32); q,sub=8,2; t=time.time()
r=(np.arange(h*sub)*q/sub+(q/sub-1)/2)/20; c=(np.arange(w*sub)*q/sub+(q/sub-1)/2)/20; out=np.zeros((D,h,w),'f4')
for i in range(0,h*sub,32):
    for j in range(0,w*sub,32):
        C=np.meshgrid(r[i:i+32],c[j:j+32],indexing='ij'); f=lambda A:np.stack([map_coordinates(A[...,a],C,order=1,cval=np.nan) for a in range(3)],-1); G,n=f(F),f(N); ok=np.isfinite(G).all(-1)&np.isfinite(n).all(-1)
        if not ok.any(): continue
        m=n[ok]; m/=np.linalg.norm(m,axis=-1,keepdims=True); d=-np.arange(-half,half+1)[:,None,None]; P=np.clip(G[ok][None]+d*m[None],1,np.array(V.shape)-3); T=np.zeros((D,)+ok.shape,'f4'); T[:,ok]=V.sample(P); a,b=ok.shape[0]//2,ok.shape[1]//2; out[:,i//2:i//2+a,j//2:j//2+b]=T[:,:a*2,:b*2].reshape(D,a,2,b,2).mean((2,4))
np.save(f'st/{k}_sv.npy',np.clip(out,0,255).astype('u1')); print(k,out.shape,'mean',out.mean(),'max',out.max(),round(time.time()-t),'s MB',V.bytes/1e6)
