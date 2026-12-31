from stack import *
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import uniform_filter,gaussian_filter,distance_transform_edt
def base(k,wy,wx):
    F=fgrid(k); g=np.kron(np.load(f'os/good_{k}.npy'),np.ones((4,4),bool)); G=np.zeros(F.shape[:2],bool); a,b=min(g.shape[0],G.shape[0]),min(g.shape[1],G.shape[1]); G[:a,:b]=g[:a,:b]; G&=np.isfinite(F).all(-1)
    pad=20; G=np.pad(G,pad); F=np.pad(F,((pad,pad),(pad,pad),(0,0)),constant_values=np.nan); wy,wx=min(wy,G.shape[0]),min(wx,G.shape[1]); I=np.pad(G.cumsum(0).cumsum(1),((1,0),(1,0))); s=I[wy:,wx:]-I[:-wy,wx:]-I[wy:,:-wx]+I[:-wy,:-wx]; y,x=np.unravel_index(s.argmax(),s.shape); G=G[y:y+wy,x:x+wx]; F=F[y:y+wy,x:x+wx]; print('window',y-pad,x-pad,'good cm2',round(G.sum()*3.7e-4,2),flush=True)
    p=np.argwhere(G); sel=p[::max(1,len(p)//1800)]; r=RBFInterpolator(sel.astype(float),F[sel[:,0],sel[:,1]],kernel='thin_plate_spline',smoothing=30,neighbors=150); q=np.argwhere(np.ones(G.shape,bool)); Z=r(q.astype(float)).reshape(*G.shape,3); d=distance_transform_edt(~G); lim=np.array([3785,6624,6624]); Z[(d>14)|~((Z>4)&(Z<lim-4)).all(-1)]=np.nan; print('residual vox',np.round(np.nanpercentile(np.linalg.norm((Z-F)[G],axis=-1),[50,95]),1),'cm2',round(float(np.isfinite(Z).all(-1).sum()*3.7e-4),2),flush=True); return Z
def build(F,k,half=160,up=20):
    ok=np.isfinite(F).all(-1); a=np.where(ok.any(1))[0]; b=np.where(ok.any(0))[0]; F=F[a[0]:a[-1]+1,b[0]:b[-1]+1]; N=normals(F); ok=np.isfinite(N).all(-1); w=gaussian_filter(ok.astype(float),5); N=np.stack([gaussian_filter(np.where(ok,N[...,c],0),5)/np.maximum(w,1e-6) for c in range(3)],-1); N/=np.linalg.norm(N,axis=-1,keepdims=True); N[~ok]=np.nan
    V=SVol('PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/',lvl=2,cap=1300,n=32,tag='L2'); d=-np.arange(-half,half+1); H,W=F.shape[0]*up,F.shape[1]*up; S=np.lib.format.open_memmap(f'st/{k}.npy','w+','u1',(len(d),H,W)); t=time.time(); lim=np.array(V.shape)-3
    for i in range(0,H,240):
        for j in (range(0,W,240) if (i//240)%2==0 else reversed(range(0,W,240))):
            a,b=min(i+240,H),min(j+240,W); G=grid(F,i,a,j,b,up); m=grid(N,i,a,j,b,up); o=np.isfinite(G).all(-1)&np.isfinite(m).all(-1)
            if not o.any(): continue
            m=m[o]; m/=np.linalg.norm(m,axis=-1,keepdims=True); P=np.clip(G[o][None]+d[:,None,None]*m[None],1,lim); T=np.zeros((len(d),)+o.shape,'u1'); T[:,o]=np.clip(np.rint(V.sample(P)),0,255); S[:,i:a,j:b]=T
        print(i,H,round(time.time()-t),'s MB',V.bytes//10**6,flush=True)
    np.save(f'st/{k}_F.npy',F); np.save(f'st/{k}_N.npy',N); S.flush(); print('done',S.shape)
if __name__=='__main__': build(base(sys.argv[1],int(sys.argv[3]),int(sys.argv[4])),sys.argv[2])
