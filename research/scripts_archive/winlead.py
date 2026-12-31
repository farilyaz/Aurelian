# new growths from marks seen on a window sheet: winlead.py PLACE SHEET TAG y,x y,x ... (pixels of the window reading) -> bg/TAG_A.. , bg/TAG_Am2/_Ap2, bg/TAG_sheet.npz. No ink is read here.
import sys,json,numpy as np
from bundle import volume,Tr,unit
from front import *
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
k,i,tag=sys.argv[1],int(sys.argv[2]),sys.argv[3]; s,vid,ct=[e for e in json.load(open('gr/eligible.json')) if e[0][5:]==k.split('_')[0]][0]
Sh=np.load(f'w2/st/{k}Ns_sh.npy')[i]; F=np.load(f'w2/st/{k}N_F.npy'); N=np.load(f'w2/st/{k}N_N.npy'); h,w=Sh.shape; C=np.meshgrid((np.arange(h)*8+3.5)/20,(np.arange(w)*8+3.5)/20,indexing='ij'); g=lambda A:np.stack([map_coordinates(A[...,j],C,order=1,mode='nearest') for j in range(3)],-1); m=g(N); m/=np.linalg.norm(m,axis=-1,keepdims=True); P=g(F)-(Sh-110)[...,None]*m
du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0); q=np.cross(du,dv); q/=np.linalg.norm(q,axis=-1,keepdims=True); q*=np.sign((q*m).sum(-1,keepdims=True)); np.savez_compressed(f'bg/{tag}_sheet.npz',P=P.astype('f4'),n=q.astype('f4'))
V=volume(s,vid); sv=V.sample(np.clip(P[::4,::4],1,np.array(V.shape)-3)); print('surface prediction on this sheet above 60: %.2f'%((sv>60).mean()),flush=True)
o0=P[0,w//2]-np.array(V.shape)/2; o0[0]=0; print('normal points outward:',round(float(q[0,w//2]@o0/np.linalg.norm(o0)),2),flush=True)
for L,a in zip('ABCDE',sys.argv[4:]):
    y,x=[min(int(t)//8,l-1) for t,l in zip(a.split(','),(h,w))]; p=P[y,x]; n=q[max(y-2,0):y+3,max(x-2,0):x+3].reshape(-1,3).mean(0); n/=np.linalg.norm(n); up=np.array([1.,0,0]); up=up-(up@n)*n; T=Tr(V,p,n,unit(up),160,190); o=start(T)
    if o: grow(T,100,0)
    M=T.st>0; print(L,'point',p.round().astype(int).tolist(),'started',bool(o),'cells',int(M.sum()),flush=True)
    if not o: continue
    G=T.X[M]; d,j=cKDTree(P.reshape(-1,3)).query(G); e=np.abs(((G-P.reshape(-1,3)[j])*q.reshape(-1,3)[j]).sum(1)); u=d<12; print('  shared cells',int(u.sum()),'median off-sheet %.2f within 3: %.2f'%(np.median(e[u]),(e[u]<3).mean()),'z',G[:,0].min().round(),G[:,0].max().round(),'window z',P[...,0].min().round(),P[...,0].max().round(),flush=True)
    c=np.where(M,1,np.nan).astype('f4'); np.savez_compressed(f'bg/{tag}_{L}.npz',X=T.X.astype('f4'),st=T.st,p=p,n=n,nw=T.nw,conf=c)
    if L=='A':
        Z=np.where(M[...,None],T.X,np.nan); nn=np.cross(np.gradient(Z,axis=1),np.gradient(Z,axis=0)); nn/=np.linalg.norm(nn,axis=-1,keepdims=True); nn=np.where(np.isfinite(nn),nn,n); nn*=np.sign((nn@n))[...,None]
        for t,e in (('m2',-2),('p2',2)): np.savez_compressed(f'bg/{tag}_A{t}.npz',X=(np.nan_to_num(T.X)+e*nn).astype('f4'),st=T.st,p=p,n=n,nw=T.nw,conf=c)
