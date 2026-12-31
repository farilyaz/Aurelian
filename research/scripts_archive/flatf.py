import sys,time,numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates,zoom
from scipy.sparse import diags,coo_matrix
from scipy.sparse.linalg import cg
from PIL import Image
k=sys.argv[1]; q=8; t=time.time(); S=np.load(f'st/{k}.npy',mmap_mode='r'); D,H,W=S.shape; h,w=H//q,W//q
v=np.empty((D,h,w),'f4')
for z in range(D): v[z]=np.asarray(S[z,:h*q,:w*q]).reshape(h,q,w,q).mean((1,3))
m=(np.asarray(S[D//2,:h*q,:w*q]).reshape(h,q,w,q)>0).mean((1,3))>.9; yy,xx=np.mgrid[:h,:w]; Y3,X3=np.broadcast_to(yy,v.shape),np.broadcast_to(xx,v.shape)
idx=np.arange(h*w).reshape(h,w); E=np.r_[np.c_[idx[:,:-1].ravel(),idx[:,1:].ravel()],np.c_[idx[:-1].ravel(),idx[1:].ravel()]]; n=len(E); G=coo_matrix((np.r_[-np.ones(n),np.ones(n)],(np.r_[np.arange(n)]*1 if False else np.r_[np.arange(n),np.arange(n)],np.r_[E[:,0],E[:,1]])),shape=(n,h*w)).tocsr()
def slopes(u,s1,sg):
    a=gaussian_filter(np.where(u<50,60,u),s1); a-=gaussian_filter(a,(12,0,0)); gz,gy,gx=np.gradient(a); del a
    J=lambda b,c:gaussian_filter(b*c,sg); zz=J(gz,gz); zx=J(gz,gx); zy=J(gz,gy); xxx=J(gx,gx); yyy=J(gy,gy); p=np.clip(-zx/(zz+1e-2),-3,3); r=np.clip(-zy/(zz+1e-2),-3,3); c=(zx**2/(zz*xxx+1e-3)+zy**2/(zz*yyy+1e-3)); L=np.clip(zz/(zz+xxx+yyy+1e-3),0,1)**2; return p,r,L
HZ=np.arange(12,D-11,4)
def track(p,r,L0):
    out=[]; f=None
    for z0 in HZ:
        f=np.full((h,w),float(z0)) if f is None else f+4
        for it in range(6):
            c=[np.clip(f,0,D-1),yy,xx]; P,Q,L=[map_coordinates(a,c,order=1) for a in(p,r,L0)]; L=L*m*((f>2)&(f<D-3))+.003; b=np.r_[((P[:,:-1]+P[:,1:])/2).ravel(),((Q[:-1]+Q[1:])/2).ravel()]; wt=np.r_[np.minimum(L[:,:-1],L[:,1:]).ravel(),np.minimum(L[:-1],L[1:]).ravel()]; WG=G.multiply(wt[:,None]).tocsr(); A=(G.T@WG).tocsr()+diags(np.full(h*w,1e-6)); g,_=cg(A,WG.T@b+1e-6*z0,x0=f.ravel(),rtol=1e-3,maxiter=80); g=g.reshape(h,w); g+=z0-np.average(g,weights=m+1e-9); e=np.abs(g-f)[m].mean(); f=(f+g)/2 if it<2 else g
            if e<.2: break
        out.append(f)
    out=np.stack(out); return np.maximum.accumulate(out+np.arange(len(HZ))[:,None,None]*1e-3,0)
def full(o):
    i=np.clip((np.arange(D)-HZ[0])/4,0,len(HZ)-1.001); a=i.astype(int); b=(i-a)[:,None,None]; ext=np.minimum(np.arange(D)-HZ[0],0)[:,None,None]+np.maximum(np.arange(D)-HZ[-1],0)[:,None,None]; return (o[a]*(1-b)+o[a+1]*b+ext).astype('f4')
M=np.broadcast_to(np.arange(D,dtype='f4')[:,None,None],v.shape).copy(); u=v
def sharp(a):
    a=np.where(m&(a>50),a,np.nan)[20:-20,h//5:-h//5,w//4:-w//5]; B=[]
    for i in range(0,a.shape[1]-40,40):
        for j in range(0,a.shape[2]-40,40): b=a[:,i:i+40,j:j+40]; B.append(np.nanvar(np.nanmean(b,(1,2))-gaussian_filter(np.nan_to_num(np.nanmean(b,(1,2)),nan=100.),8))/np.nanmean(np.nanvar(b,0)))
    return float(np.nanmedian(B))
import warnings; warnings.filterwarnings('ignore'); print('sharpness start',round(sharp(v),4),flush=True)
for ps,(s1,sg) in enumerate([((1.5,1.5,1.5),(6,4,4)),((1.2,1.,1.),(4,3,3)),((1.,.8,.8),(3,2,2)),((1.,.8,.8),(3,2,2))]):
    o=full(track(*slopes(u,s1,sg))); M2=map_coordinates(M,[np.clip(o,0,D-1),Y3,X3],order=1); u2=map_coordinates(v,[np.clip(M2,0,D-1),Y3,X3],order=1); s=sharp(u2); print('pass',ps+1,'sharpness',round(s,4),round(time.time()-t),'s',flush=True)
    M=M2; u=u2
np.save(f'st/{k}_map.npy',M); np.save(f'st/{k}_fl.npy',np.clip(u,0,255).astype('u1')); np.save(f'st/{k}_mask.npy',m)
I=np.hstack([np.vstack([v[:,h//2],u[:,h//2]]),np.vstack([v[:,:,w//2],u[:,:,w//2]])]); Image.fromarray(np.clip((zoom(I,(2,4),order=1)-60)*1.6,0,255).astype('u1')).save(f'st/{k}_fl.png')
