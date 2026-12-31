import sys; sys.path.insert(0,'/private/tmp/claude-501/s/203288816094/scratchpad/scroll')
from render import *
from scipy.ndimage import affine_transform
def upright(X,shape):
    Y=X.astype('f8').copy(); Y[(Y<=0).any(-1)]=np.nan; gr=np.nanmean(np.gradient(Y[...,0],axis=0)); gc=np.nanmean(np.gradient(Y[...,0],axis=1)); th=np.arctan2(gc,gr)
    c,s=np.cos(th),np.sin(th); A=np.array([[c,-s],[s,c]]); h=np.array(Y.shape[:2]); L=int(np.ceil(np.hypot(*h)))+2; o=(h-1)/2-A@np.array([(L-1)/2]*2)
    Z=np.stack([affine_transform(Y[...,k],A,o,(L,L),order=1,cval=np.nan) for k in range(3)],-1)
    r=Z[...,1:]-np.array(shape)[1:]/2; r/=np.linalg.norm(r,axis=-1,keepdims=True); out=np.nanmean((normals(Z)[...,1:]*r).sum(-1)); fl=out<0
    if fl: Z=Z[:,::-1]
    ok=np.isfinite(Z).all(-1); a=np.where(ok.any(1))[0]; b=np.where(ok.any(0))[0]; Z=Z[a[0]:a[-1]+1,b[0]:b[-1]+1]
    return Z,round(np.degrees(th),1),fl,round(float(abs(out)),2)
def rend(vol,Z,out,half=12,up=20,tile=240):
    N=normals(Z); H0,W0=Z.shape[0]*up,Z.shape[1]*up; d=-np.arange(-half,half+1); S=np.lib.format.open_memmap(out,'w+','u1',(len(d),H0,W0))
    for i in range(0,H0,tile):
        g=slice(i//up,min((i+tile)//up+1,Z.shape[0])); p=Z[g].reshape(-1,3); m=N[g].reshape(-1,3); k=np.isfinite(p).all(-1)&np.isfinite(m).all(-1)
        if not k.any(): continue
        q0=np.concatenate([p[k]+e*m[k] for e in(-half,0,half)]); vol.ensure(sorted(set(map(tuple,(q0.astype(int)//128).tolist()))))
        for j in range(0,W0,tile):
            a,b=min(i+tile,H0),min(j+tile,W0); G=grid(Z,i,a,j,b,up); M=grid(N,i,a,j,b,up); ok=np.isfinite(G).all(-1)&np.isfinite(M).all(-1)
            if not ok.any(): continue
            m=M[ok]; m/=np.linalg.norm(m,axis=-1,keepdims=True); T=np.zeros((len(d),)+ok.shape,'u1'); T[:,ok]=np.clip(np.rint(vol.sample(G[ok][None]+d[:,None,None]*m[None])),0,255); S[:,i:a,j:b]=T
    S.flush(); return S.shape
