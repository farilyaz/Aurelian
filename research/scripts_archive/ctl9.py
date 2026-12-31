import stacks as T, sys
from stacks import *
z='PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/'
X=np.load('ctl/w047_mesh.npy').astype('f8'); X[(X<=0).any(-1)]=np.nan; st=np.nanmedian(np.linalg.norm(np.diff(X,axis=1),axis=-1)); print('step',st,X.shape)
f=st/20; H,W=X.shape[:2]; cy,cx=int((1536+1280)/5840*H),int((2944+1280)/8440*W); hy,hx=int(50/f),int(56/f); y0,x0=max(cy-hy,0),max(cx-hx,0); sub=X[y0:cy+hy,x0:cx+hx]
G=np.stack([map_coordinates(sub[...,i],np.meshgrid(np.arange(0,sub.shape[0]-1,1/f),np.arange(0,sub.shape[1]-1,1/f),indexing='ij'),order=1,cval=np.nan) for i in range(3)],-1); print('window',G.shape,np.isfinite(G).all(-1).mean())
class CV(SVol):
    def __init__(s,_,**k): k['tag']='C9'; k['lvl']=0; super().__init__(z,**k); print('vol',s.shape)
T.SVol=CV; T.build(G,'C9',half=60)
