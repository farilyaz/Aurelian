# (1) is the reference itself on a predicted sheet? (2) does the grown grid stay on a sheet BETWEEN neighbouring cells? bgedge.py LIST PREFIX ids -> bg/*_edge.npz
import json,sys,numpy as np
from scipy.ndimage import gaussian_filter,label,uniform_filter
from bundle import volume
from front import samp
L=json.load(open(sys.argv[1])); pre=sys.argv[2]
def samp_old(V,P):
    Q=P.reshape(-1,3); out=np.zeros(len(Q),'f4'); ok=np.isfinite(Q).all(1); k=np.full(len(Q),-1,'i8'); q=(Q[ok]//64).astype('i8'); k[ok]=q[:,0]*10**8+q[:,1]*10**4+q[:,2]; o=np.argsort(k); o=o[k[o]>=0]; b=np.r_[0,np.flatnonzero(np.diff(k[o]))+1,len(o)]
    V.ensure(sorted(set(map(tuple,q.tolist())))) if len(set(map(tuple,q.tolist())))<V.cap else None
    for x,y in zip(b[:-1],b[1:]): out[o[x:y]]=V.sample(Q[o[x:y]])
    return out.reshape(P.shape[:-1])
def tube(V,P,N,r): return np.max(np.stack([samp(V,P+t*N) for t in np.arange(-r,r+1)]),0)
for i in map(int,sys.argv[3].split(',')):
    s,v=L[i][3:5]; V=volume(s,v); z=np.load(f'bg/{pre}{i}.npz'); G,st=z['X'].astype(float),z['st']; S=np.load(f'bg/{pre}{i}_sd.npy')
    m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9
    R=G-S[...,None]*m; ron=tube(V,R,m,2)>60; f=np.arange(1,8)/8; E=[]
    M=np.where(np.isfinite(m),m,0); M=np.stack([gaussian_filter(M[...,k],1) for k in range(3)],-1); M/=np.linalg.norm(M,axis=-1,keepdims=True)+1e-9; M[st==0]=np.nan
    for ax in(0,1):
        a=[slice(None)]*2; b=[slice(None)]*2; a[ax]=slice(None,-1); b[ax]=slice(1,None); A,B=G[tuple(a)],G[tuple(b)]; g=np.isfinite(A).all(-1)&np.isfinite(B).all(-1); nn=M[tuple(a)]; e=np.stack([tube(V,A+(B-A)*t,nn,2) for t in f],-1); ln=np.linalg.norm(B-A,axis=-1); E.append(np.where(g&(ln<45),(e>60).mean(-1),0))
    np.savez_compressed(f'bg/{pre}{i}_edge.npz',ex=E[1],ey=E[0],ron=ron)
    k=np.isfinite(S); a=np.abs(S); print('==',i,s,'reference on a sheet: %.2f of compared | all %.3f | where ref on a sheet: n %d good %.3f off>8 %.3f'%(ron[k].mean(),(a[k]<3).mean(),(k&ron).sum(),(a[k&ron]<3).mean(),(a[k&ron]>8).mean()),flush=True)
    for T in(.85,.99):
      ge=np.zeros(st.shape); gn=np.zeros(st.shape)
      for ax,e in enumerate(E):
        a_=[slice(None)]*2; b_=[slice(None)]*2; a_[ax]=slice(None,-1); b_[ax]=slice(1,None); a_,b_=tuple(a_),tuple(b_); q=(st[a_]>0)&(st[b_]>0); ge[a_]+=q&(e>=T); ge[b_]+=q&(e>=T); gn[a_]+=1; gn[b_]+=1
      for w in(3,5,9):
        d=uniform_filter(ge/4,w); 
        for th in(.7,.85,.95):
            C,n=label((st>0)&(d>=th)); 
            if not n: continue
            l=C[80,95] or np.bincount(C[C>0]).argmax(); K=C==l; q=K&k; qr=q&ron; print('  edge %.2f win %d thr %.2f area %.2f cm2 | n %d good %.3f | ref-on n %d good %.3f off>8 %.3f'%(T,w,th,K.sum()*(20*9.366e-4)**2,q.sum(),(a[q]<3).mean(),qr.sum(),(a[qr]<3).mean(),(a[qr]>8).mean()))
