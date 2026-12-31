# known ink (organisers' sharp-scan maps) carried onto my peeled sheets, and compared: truth.py KEY [prefix]
import sys,glob,os,numpy as np
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,zoom,gaussian_filter
from scipy.stats import rankdata
k=sys.argv[1]; q,step=8,20; F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); Sh=np.load(f'st/{k}_sh.npy'); D=np.load(f'st/{k}_map.npy',mmap_mode='r').shape[0]; n,h,w=Sh.shape; half=D//2
C=np.meshgrid((np.arange(h)*q+3.5)/step,(np.arange(w)*q+3.5)/step,indexing='ij'); f=lambda A:np.stack([map_coordinates(np.nan_to_num(A[...,i]),C,order=1,mode='nearest') for i in range(3)],-1); G,m=f(F),f(N); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9
P=G[None]-(Sh-half)[...,None]*m[None]; lo,hi=P.reshape(-1,3).min(0)-12,P.reshape(-1,3).max(0)+12; T=np.full(Sh.shape,np.nan,'f4'); best=np.full(Sh.shape,9.,'f4'); who=np.zeros(Sh.shape,'U4')
for fn in sorted(glob.glob('w1447/w*.npy')):
    wn=fn[-8:-4]; J=f'p1447/{wn}.png'
    if not os.path.exists(J): continue
    X=np.load(fn); b=np.isfinite(X).all(-1)&((X>lo)&(X<hi)).all(-1)
    if b.sum()<20: continue
    ys,xs=np.nonzero(b); y0,y1,x0,x1=max(ys.min()-1,0),ys.max()+2,max(xs.min()-1,0),xs.max()+2; gy,gx=np.meshgrid(np.linspace(y0,y1-1,(y1-y0)*3),np.linspace(x0,x1-1,(x1-x0)*3),indexing='ij'); Z=np.stack([map_coordinates(X[...,i],[gy,gx],order=1) for i in range(3)],-1); ok=np.isfinite(Z).all(-1)&((Z>lo)&(Z<hi)).all(-1)
    I=np.asarray(Image.open(J).convert('L')).astype('f4'); ink=map_coordinates(I,[(gy[ok]+.5)*I.shape[0]/X.shape[0]-.5,(gx[ok]+.5)*I.shape[1]/X.shape[1]-.5],order=1,mode='nearest'); d,j=cKDTree(Z[ok]).query(P.reshape(-1,3),distance_upper_bound=8); s=np.isfinite(d); nd=np.full(d.shape,99.); 
    V=P.reshape(-1,3)[s]-Z[ok][j[s]]; nn=np.broadcast_to(m[None],P.shape).reshape(-1,3)[s]; nd[s]=np.abs((V*nn).sum(-1)); u=(nd<best.ravel()); idx=np.flatnonzero(u); best.ravel()[idx]=nd[idx]; T.ravel()[idx]=ink[j[idx]]; who.ravel()[idx]=wn
np.savez_compressed(f's4/{k}_truth.npz',T=T,best=best); rk=lambda a:rankdata(a); pre=sys.argv[2] if len(sys.argv)>2 else 's4'
def auc(s,y): r=rk(s); p=y.sum(); return (r[y].sum()-p*(p+1)/2)/(p*(len(y)-p))
A=[]
for i in range(n):
    fn=f'{pre}/{k}_{i:02d}.npz'
    if not os.path.exists(fn): continue
    d=np.load(fn); t=T[i]; hh,ww=d['f'].shape[0]//8,d['f'].shape[1]//8; pool=lambda a:a[:hh*8,:ww*8].reshape(hh,8,ww,8).mean((1,3)); a,r=pool(d['f'].astype('f4')),pool(d['r'].astype('f4')); t=t[:hh,:ww]; on=best[i][:hh,:ww]; ok=(on<3)&(a>0); y=t>110
    if ok.sum()<2000 or y[ok].sum()<100: print(i,'too little known ink',ok.sum()); continue
    names,c=np.unique(who[i][:hh,:ww][ok],return_counts=True); print(f'sheet {i:2d} mostly {names[c.argmax()]} ({c.max()/c.sum():.2f}) covered {ok.mean():.2f} known ink {y[ok].mean():.3f} | AUC forward {auc(a[ok],y[ok]):.3f} backward {auc(r[ok],y[ok]):.3f} corr {np.corrcoef(a[ok],t[ok])[0,1]:.2f}'); A.append((a[ok],r[ok],y[ok]))
if A: a,r,y=[np.concatenate(x) for x in zip(*A)]; print('ALL AUC forward',round(auc(a,y),3),'backward',round(auc(r,y),3))
