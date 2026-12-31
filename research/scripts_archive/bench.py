# how constant is the flattened depth of independently traced sheets? bench.py KEY...
import sys,glob,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,zoom
def run(k,q=8,step=20):
    F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); M=np.load(f'st/{k}_map.npy'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=M.shape; half=D//2
    r=(np.arange(h)*q+(q-1)/2)/step; c=(np.arange(w)*q+(q-1)/2)/step; C=np.meshgrid(r,c,indexing='ij'); f=lambda A:np.stack([map_coordinates(np.nan_to_num(A[...,i]),C,order=1,mode='nearest') for i in range(3)],-1); G,n=f(F),f(N); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; ok=mk&(G.min(-1)>0)
    P=np.argwhere(ok); lev=np.arange(D); T={}
    S=slice(None,None,20); pts=np.concatenate([G[ok]-(i-half)*n[ok] for i in range(0,D,10)]); idx=np.concatenate([np.c_[np.full(len(P),i),P] for i in range(0,D,10)]); t=cKDTree(pts); lo,hi=pts.min(0)-9,pts.max(0)+9; out=[]
    for fn in sorted(glob.glob('w139/w*.npy')):
        X=np.load(fn); b=np.isfinite(X).all(-1)&((X>lo)&(X<hi)).all(-1)
        if b.sum()<20: continue
        ys,xs=np.nonzero(b); X=X[max(ys.min()-1,0):ys.max()+2,max(xs.min()-1,0):xs.max()+2]; X=np.stack([zoom(X[...,i],3,order=1) for i in range(3)],-1).reshape(-1,3); X=X[np.isfinite(X).all(-1)&((X>lo)&(X<hi)).all(-1)]
        d,j=t.query(X,distance_upper_bound=7); s=np.isfinite(d); X=X[s]; j=idx[j[s]]; y,x=j[:,1],j[:,2]; i=half-((X-G[y,x])*n[y,x]).sum(-1); s=(i>4)&(i<D-5); y,x,i=y[s],x[s],i[s]
        if len(i)<60: continue
        col=np.asarray(M[:,y,x]) ; L=np.array([np.interp(a,col[:,m],lev) for m,a in enumerate(i)]); s=(L>4)&(L<D-5); i,L=i[s],L[s]
        if len(L)<150: continue
        out.append((fn[-8:-4],len(L),i.std(),np.abs(i-np.median(i)),np.median(L),L.std(),np.abs(L-np.median(L))))
    out.sort(key=lambda o:o[4]); sp=np.median(np.diff([o[4] for o in out])) if len(out)>2 else np.nan
    print(f'== {k}: {len(out)} traced sheets cross the stack, median spacing {sp:.1f} layers')
    if '-v' in sys.argv:
     for o in out: print(f'   {o[0]} pts {o[1]:5d} depth {o[4]:5.0f} | median error before {np.median(o[3]):5.1f} after {np.median(o[6]):5.1f} | within half a sheet: before {np.mean(o[3]<sp/2):.2f} after {np.mean(o[6]<sp/2):.2f}')
    if not out: return
    a=np.concatenate([o[3] for o in out]); b=np.concatenate([o[6] for o in out]); print(f'   ALL: median error {np.median(a):.1f} -> {np.median(b):.1f} layers ({np.median(b)*9.362:.0f} um); within half a sheet {np.mean(a<6.2):.2f} -> {np.mean(b<6.2):.2f}; within 2 layers {np.mean(a<2):.2f} -> {np.mean(b<2):.2f}')
for k in [a for a in sys.argv[1:] if a!='-v']: run(k)
