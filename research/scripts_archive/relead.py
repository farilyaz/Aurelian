# independent re-growths and depth shifts for a lead: relead.py NAME r,c r,c r,c -> bg/NAME_A.. (same sheet, other starting cells) and bg/NAME_m2,_p2
import sys,json,numpy as np
from bundle import volume,Tr,unit
from front import *
nm=sys.argv[1]; b=np.load(f'bg/{nm}.npz'); X=b['X'].astype(float); ok=b['st']>0; tag=nm[1:].split('_')[0]; s,vid,ct=[e for e in json.load(open('gr/eligible.json')) if e[0][5:]==tag][0]; n0=b['n']; X[~ok]=np.nan
du=np.gradient(X,axis=1); dv=np.gradient(X,axis=0); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True); c=np.argwhere(np.isfinite(N[...,0])); k=c[np.linalg.norm(c-[95,80],axis=1).argsort()[:200]]; m=np.nanmean(N[k[:,0],k[:,1]],0); N*=np.sign(m@n0)
if len(sys.argv)==2: sys.exit()
V=volume(s,vid); N[~ok]=np.nan
for L,a in zip('ABCDE',sys.argv[2:]):
    a=np.array(list(map(int,a.split(',')))); g=np.isfinite(N[...,0]); c=np.argwhere(g); r,q=c[np.linalg.norm(c-a,axis=1).argmin()]; n=np.nanmean(N[r-2:r+3,q-2:q+3].reshape(-1,3),0); n/=np.linalg.norm(n); up=np.array([1.,0,0]); up=up-(up@n)*n; T=Tr(V,X[r,q],n,unit(up),160,190); o=start(T); 
    if o: grow(T,100,0)
    M=T.st>0; print(L,'cell',r,q,'started',bool(o),'cells',int(M.sum()),flush=True)
    if not o: continue
    # sheet agreement with the first growth: distance along the normal at the nearest first-growth cell
    from scipy.spatial import cKDTree
    A=X[g]; d,i=cKDTree(A).query(T.X[M]); h=np.abs(((T.X[M]-A[i])*N[g][i]).sum(1)); w=d<15; print('  shared cells',int(w.sum()),'median off-sheet %.2f, within 3: %.2f'%(np.median(h[w]),(h[w]<3).mean()),flush=True)
    np.savez_compressed(f'bg/{nm}{L}.npz',X=T.X.astype('f4'),st=T.st,p=X[r,q],n=n,nw=T.nw,conf=np.where(M,1,np.nan).astype('f4'))
from scipy.ndimage import generic_filter
Nf=np.where(np.isfinite(N),N,n0)
for L,e in (('m2',-2),('p2',2)): np.savez_compressed(f'bg/{nm}{L}.npz',X=(np.nan_to_num(X)+e*Nf).astype('f4'),st=b['st'],p=b['p'],n=n0,nw=b['nw'],conf=b['conf'])
