from up import *
from shard import SVol
import glob,tifffile,sys
from PIL import Image
M=np.load('reg/M.npy'); A=np.linalg.inv(M[:,:3])
def fgrid(k):
    X=np.stack([tifffile.imread(f'm1203/auto_grown_{k}/{c}.tif') for c in 'zyx'],-1); Z,*q=upright(X,(18977,6844,6844)); F=(Z-M[:,3])@A.T; F[~((F>14)&(F<np.array([3785,6624,6624])-14)).all(-1)]=np.nan; ok=np.isfinite(F).all(-1); a=np.where(ok.any(1))[0]; b=np.where(ok.any(0))[0]; return F[a[0]:a[-1]+1,b[0]:b[-1]+1]
if __name__=='__main__':
    k=sys.argv[1]; half=int(sys.argv[2]); F=fgrid(k); N=normals(F)
    # smooth normals so long excursions do not cross
    from scipy.ndimage import gaussian_filter
    ok=np.isfinite(N).all(-1); w=gaussian_filter(ok.astype(float),6); N=np.stack([gaussian_filter(np.where(ok,N[...,c],0),6)/np.maximum(w,1e-6) for c in range(3)],-1); N/=np.linalg.norm(N,axis=-1,keepdims=True); N[~ok]=np.nan
    V=SVol('PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/',lvl=2,cap=1300,n=32,tag='L2'); V.S; up=20; d=-np.arange(-half,half+1); H,W=F.shape[0]*up,F.shape[1]*up; S=np.lib.format.open_memmap(f'st/{k}.npy','w+','u1',(len(d),H,W)); t=time.time()
    lim=np.array(V.shape)-3
    for i in range(0,H,240):
        for j in range(0,W,240):
            a,b=min(i+240,H),min(j+240,W); G=grid(F,i,a,j,b,up); m=grid(N,i,a,j,b,up); o=np.isfinite(G).all(-1)&np.isfinite(m).all(-1)
            if not o.any(): continue
            m=m[o]; m/=np.linalg.norm(m,axis=-1,keepdims=True); P=np.clip(G[o][None]+d[:,None,None]*m[None],1,lim); T=np.zeros((len(d),)+o.shape,'u1'); T[:,o]=np.clip(np.rint(V.sample(P)),0,255); S[:,i:a,j:b]=T
        print(i,H,round(time.time()-t),'s MB',V.bytes//10**6,flush=True)
    np.save(f'st/{k}_F.npy',F); np.save(f'st/{k}_N.npy',N)
    a=np.asarray(S[:,:,W//2-3:W//2+3]).mean(-1); b=np.asarray(S[:,H//2-3:H//2+3]).mean(1); I=np.zeros((2*len(d)+10,max(H,W)),'u1'); I[:len(d),:W]=b; I[len(d)+10:,:H]=a; Image.fromarray(I).resize((I.shape[1]*3//2,I.shape[0]*3//2)).save(f'st/{k}.png'); print('done',S.shape)
