# self-check without any reference: grow again from other points of a grown piece and see where the growths agree. vote.py NAME VOLID SAMPLE [spacing] [rounds] -> bg/NAME_v.npz (each regrowth) 
import sys,time,json,numpy as np
from bundle import volume,Tr,unit
from front import *
from scipy.ndimage import distance_transform_edt
nm,vid,s=sys.argv[1:4]; sp=int(sys.argv[4]) if len(sys.argv)>4 else 30; rd=int(sys.argv[5]) if len(sys.argv)>5 else 90
z=np.load(f'bg/{nm}.npz'); X,st=z['X'].astype(float),z['st']; k=st>0; V=volume(s,vid); D=distance_transform_edt(np.pad(k,1))[1:-1,1:-1]; c=np.array(k.shape)//2; seeds=[]; free=D>=4; free&=np.hypot(*(np.mgrid[:k.shape[0],:k.shape[1]]-c[:,None,None]))>=sp*.8
while free.any() and len(seeds)<14:
    y,x=np.unravel_index(np.where(free,D,-1).argmax(),k.shape); seeds.append((int(y),int(x))); free&=np.hypot(*(np.mgrid[:k.shape[0],:k.shape[1]]-np.array([y,x])[:,None,None]))>=sp
print(len(seeds),'seeds',flush=True); out=[]; t0=time.time()
for y,x in seeds:
    P,N,_,_=fit(X,k,np.array([y]),np.array([x])); u=X[min(y+2,k.shape[0]-1),x]-X[y-2,x]; u=u if np.isfinite(u).all() else np.cross(N[0],[0,0,1.]); th=np.random.default_rng(y*1000+x).uniform(0,2*np.pi); u=unit(u-(u@N[0])*N[0]); u=np.cos(th)*u+np.sin(th)*np.cross(N[0],u); T=Tr(V,P[0],N[0],u,120,120); o=start(T)
    if o: grow(T,rd,0)
    out.append((T.X.astype('f4'),T.st)); print((y,x),o,int((T.st>0).sum()),round(time.time()-t0),'s',flush=True)
np.savez_compressed(f'bg/{nm}_v.npz',X=np.stack([a for a,b in out]),st=np.stack([b for a,b in out]),seeds=np.array(seeds)); print('DONE',flush=True)
