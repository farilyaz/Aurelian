import sys; sys.path.insert(0,'.')
from render import *
X=np.load('ctl/w047_mesh.npy'); V=Vol('PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/'); A=render(V,X,box=(2400,2640,3600,3840)).astype('f')
R=np.load('ctl/w047.npy',mmap_mode='r')[:,2400-1536:2640-1536,3600-2944:3840-2944].astype('f')
for o in(-8,-5,5,8): print(o,[(k,round(float(np.corrcoef(A[12+o].ravel(),R[k].ravel())[0,1]),2)) for k in(14-8,14-5,14+5,14+8)])
# does +normal (as computed) point away from the scroll centre?
Y=X.astype('f8').copy(); Y[(Y<=0).any(-1)]=np.nan; N=normals(Y); c=np.array(V.shape)[1:]/2; r=Y[...,1:]-c; r/=np.linalg.norm(r,axis=-1,keepdims=True); print('control: normal.outward',np.nanmean((N[...,1:]*r).sum(-1)),' z step along rows/cols',np.nanmean(np.gradient(Y[...,0],axis=0)),np.nanmean(np.gradient(Y[...,0],axis=1)))
