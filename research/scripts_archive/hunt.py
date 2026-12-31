# grow short pieces from random clean points of an unread scroll: hunt.py INDEX(gr/eligible.json) K [seed] -> bg/q{SCROLL}_{k}.npz. No ink is looked at when choosing.
import sys,json,os,time,numpy as np
from bundle import volume,Tr,unit
from front import *
from scipy.ndimage import gaussian_filter
i,K=int(sys.argv[1]),int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 1; s,vid,ct=json.load(open('gr/eligible.json'))[i]; V=volume(s,vid); sh=np.array(V.shape); rng=np.random.default_rng([seed,i]); got=[]; tries=big=0; t0=time.time(); tag=s[5:]
while len(got)<K and tries<4000 and big<K*10:
    tries+=1; a=rng.uniform(0,2*np.pi); rr=np.sqrt(rng.uniform(0,1))*.46*sh[1]; p=np.array([rng.uniform(.1,.9)*sh[0],sh[1]/2+rr*np.sin(a),sh[2]/2+rr*np.cos(a)]); g=np.stack(np.meshgrid(*[np.arange(-24,25)]*3,indexing='ij'),-1)+p.round()
    if (g.reshape(-1,3).min(0)<80).any() or (g.reshape(-1,3).max(0)>sh-80).any() or any(np.linalg.norm(p-q)<1500 for q in got): continue
    B=V.sample(g); on=B>60
    if not .04<on.mean()<.45: continue
    u=gaussian_filter(B.astype('f4'),2); G=np.stack(np.gradient(u),-1)[8:-8,8:-8,8:-8].reshape(-1,3); w,v=np.linalg.eigh(G.T@G); 
    if (w[2]-w[1])/w.sum()<.6: continue
    n=v[:,2]; c=np.argwhere(on); c=c[np.linalg.norm(c-24,axis=1).argmin()]
    if np.linalg.norm(c-24)>12: continue
    q=p.round()+c-24; o=q-sh/2; o[0]=0; n=n*np.sign(n@o) if n@o!=0 else n; up=np.array([1.,0,0]); up=up-(up@n)*n
    if np.linalg.norm(up)<.3: continue
    T=Tr(V,q,n,unit(up),160,190)
    if not start(T): continue
    big+=1; grow(T,100,0); m=int((T.st>0).sum()); print(s,'try',tries,'point',q.astype(int).tolist(),'cells',m,round(time.time()-t0),'s',flush=True)
    if m<2800: continue
    k=len(got); got.append(q); np.savez_compressed(f'bg/q{tag}_{seed}{k}.npz',X=T.X.astype('f4'),st=T.st,p=q,conf=np.where(T.st>0,1,np.nan).astype('f4'),nw=T.nw,n=n)
print(s,'pieces',len(got),'grown',big,'tries',tries,round(time.time()-t0),'s',flush=True)
