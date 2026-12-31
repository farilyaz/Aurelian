# line up the December 2026 (pag1000) reconstruction with the older one around a piece, and write the piece in the new coordinates: recon.py NAME OLDCT NEWCT -> bg/NAMEn.npz
import sys,numpy as np
from shard import SVol
def cube(V,c,h):
    g=np.stack(np.meshgrid(*[np.arange(-h,h)]*3,indexing='ij'),-1)+np.round(c); return V.sample(np.clip(g,1,np.array(V.shape)-3)).astype('f4')
def shift(a,b): # returns s so that a(x) ~ b(x+s)
    w=np.hanning(a.shape[0]); W=w[:,None,None]*w[None,:,None]*w[None,None,:]; A=np.fft.fftn((a-a.mean())*W); B=np.fft.fftn((b-b.mean())*W); c=np.fft.ifftn(np.conj(A)*B).real; c/=np.sqrt((abs(A)**2).mean()*(abs(B)**2).mean())*1.0; k=np.array(np.unravel_index(c.argmax(),c.shape)); n=a.shape[0]; return (k+n//2)%n-n//2, float(c.max())
if __name__=='__main__':
    nm,o,w=sys.argv[1:4]; O=SVol(o,lvl=0,cap=200,n=16); N=SVol(w,lvl=0,cap=200,n=16); b=np.load(f'bg/{nm}.npz'); X=b['X'].astype(float); s=b['st']>0; print('shapes',O.shape,N.shape); P=X[s]; rng=np.random.default_rng(0); dz=(np.array(N.shape)-np.array(O.shape))/2; best=None
    a=cube(O,b['p'],64)
    for g in (np.zeros(3),dz.round(),2*dz.round()):
        t,c=shift(a,cube(N,b['p']+g,64)); print('guess',g,'shift',t+g,'match',round(c,3))
        if best is None or c>best[1]: best=(t+g,c)
    S=[];C=[]; Q=P[rng.choice(len(P),14,replace=False)]
    for q in Q: t,c=shift(cube(O,q,48),cube(N,np.round(q)+best[0],48)); S.append(t+best[0]); C.append(c)
    S=np.array(S,float); C=np.array(C); k=C>.3; print('match',C.round(2).tolist(),'usable',k.sum()); assert k.sum()>=6,'cannot line up'
    zc=Q[k][:,0].mean(); m=np.median(S[k],0); k&=(abs(S-m)<=6).all(1); D=np.stack([np.ones(k.sum()),Q[k][:,0]-zc],1); F=np.linalg.lstsq(D,S[k],rcond=None)[0]; print('shift',F[0].round(2),'per 1000 z',(F[1]*1000).round(2),'left over',np.abs(S[k]-D@F).max(0).round(2)); f=lambda X:X+F[0]+(X[...,:1]-zc)*F[1]
    d={x:b[x] for x in b.files}; d['X']=f(X).astype('f4'); d['p']=f(b['p'].astype(float)); np.savez_compressed(f'bg/{nm}n.npz',**d); a=O.sample(P); c=N.sample(f(P)); print('brightness old %.0f+-%.0f new %.0f+-%.0f'%(a.mean(),a.std(),c.mean(),c.std()))
