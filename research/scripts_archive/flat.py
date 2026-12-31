import sys,time,numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,map_coordinates,zoom
from scipy.sparse import diags,csr_matrix,coo_matrix
from scipy.sparse.linalg import cg
from PIL import Image
k=sys.argv[1]; q=4; t=time.time(); S=np.load(f'st/{k}.npy',mmap_mode='r'); D,H,W=S.shape; h,w=H//q,W//q
v=np.empty((D,h,w),'f4')
for z in range(D): v[z]=np.asarray(S[z,:h*q,:w*q]).reshape(h,q,w,q).mean((1,3))
m=(np.asarray(S[D//2,:h*q,:w*q]).reshape(h,q,w,q)>0).mean((1,3))>.9
void=v<50; vs=np.where(void,60,v); vs=gaussian_filter(vs,(1.2,.8,.8)); gz,gy,gx=np.gradient(vs); del vs
sg=(4,2.5,2.5); Jzz=gaussian_filter(gz*gz,sg); Jzy=gaussian_filter(gz*gy,sg); Jzx=gaussian_filter(gz*gx,sg); Jyy=gaussian_filter(gy*gy,sg); Jxx=gaussian_filter(gx*gx,sg); del gz,gy,gx
p=np.clip(-Jzx/(Jzz+1e-3),-4,4); r=np.clip(-Jzy/(Jzz+1e-3),-4,4); lin=np.clip((Jzz-Jyy-Jxx)/(Jzz+Jyy+Jxx+1e-3),0,1); print('slopes',round(time.time()-t),'s; median certainty',round(float(np.median(lin[:,m])),2))
yy,xx=np.mgrid[:h,:w]; idx=np.arange(h*w).reshape(h,w); ex=(idx[:,:-1].ravel(),idx[:,1:].ravel()); ey=(idx[:-1].ravel(),idx[1:].ravel()); ne=len(ex[0]); n2=len(ey[0]); R=np.arange(ne+n2); G=coo_matrix((np.r_[-np.ones(ne+n2),np.ones(ne+n2)],(np.r_[R,R],np.r_[ex[0],ey[0],ex[1],ey[1]])),shape=(ne+n2,h*w)).tocsr()
def horizon(z0,h0=None):
    f=np.full((h,w),float(z0)) if h0 is None else h0.copy()
    for it in range(10):
        c=[np.clip(f,0,D-1),yy,xx]; P=map_coordinates(p,c,order=1); Q=map_coordinates(r,c,order=1); L=map_coordinates(lin,c,order=1)*m*((f>2)&(f<D-3))+.003
        b=np.r_[((P[:,:-1]+P[:,1:])/2).ravel(),((Q[:-1]+Q[1:])/2).ravel()]; wt=np.r_[np.minimum(L[:,:-1],L[:,1:]).ravel(),np.minimum(L[:-1],L[1:]).ravel()]; WG=G.multiply(wt[:,None]).tocsr(); A=(G.T@WG).tocsr(); a=1e-6; A=A+diags(np.full(h*w,a)); rhs=WG.T@b+a*z0
        g,_=cg(A,rhs,x0=f.ravel(),rtol=1e-4,maxiter=150); g=g.reshape(h,w); g+=z0-np.average(g,weights=m+1e-9); e=np.abs(g-f)[m].mean(); f=.5*f+.5*g if it<3 else g
        if e<.15: break
    return f,e
HZ=np.arange(20,D-19,4); out=[]; prev=None
for z0 in HZ: f,e=horizon(z0,None if prev is None else prev+4); prev=f; out.append(f)
out=np.stack(out); np.save(f'st/{k}_hz.npy',out.astype('f4')); print('horizons',out.shape,round(time.time()-t),'s','crossings',round(float((np.diff(out,axis=0)<=0)[:,m].mean()),4),'last change',round(e,2))
# flattened stack and its layer contrast vs unflattened
Z=np.arange(D); full=np.stack([gaussian_filter1d(np.zeros(1),1) for _ in [0]]); FL=np.zeros_like(v); hh=np.empty_like(v)
for y in range(h):
    for x in range(w): hh[:,y,x]=np.interp(Z,HZ,out[:,y,x],left=np.nan,right=np.nan)
FL=map_coordinates(v,[np.nan_to_num(hh,nan=0),*np.broadcast_arrays(yy[None],xx[None])] if False else [np.nan_to_num(hh,nan=0),np.broadcast_to(yy,hh.shape),np.broadcast_to(xx,hh.shape)],order=1); FL[~np.isfinite(hh)]=0
sem=lambda a:float(np.var(np.nanmean(np.where(m,a,np.nan),(1,2))[24:-24])/np.nanmean(np.nanvar(np.where(m,a,np.nan)[24:-24],0))); print('layer sharpness before',round(sem(v),4),'after',round(sem(FL),4))
np.save(f'st/{k}_fl.npy',FL.astype('u1')); I=np.vstack([v[:,h//2],FL[:,h//2]]); J=np.vstack([v[:,:,w//2],FL[:,:,w//2]]); I=np.hstack([zoom(I,(2,4),order=1),zoom(J,(2,4),order=1)]); Image.fromarray(np.clip((I-60)*1.6,0,255).astype('u1')).save(f'st/{k}_fl.png'); print(I.shape,round(time.time()-t),'s')
