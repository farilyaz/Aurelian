import numpy as np,glob,json
from shard import *
from PIL import Image
J=json.load(open('seeds_PHerc1447.json')); vid='20250521151220'
S=SVol(f'PHerc1447/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/',cap=800); C=SVol(J['path'],cap=800); print('shapes',S.shape,C.shape)
z=np.load('gr/1447_0Ns_09.npz'); X,st=z['X'].astype(float),z['st']; r,c=np.nonzero(st==1); print('rows',r.min(),r.max(),'cols',c.min(),c.max(),'z range',np.nanmin(X[...,0]),np.nanmax(X[...,0]),'y',np.nanmin(X[...,1]),np.nanmax(X[...,1]),'x',np.nanmin(X[...,2]),np.nanmax(X[...,2]))
off=np.arange(-40,41)
def edge(name,y,x,dy,dx):
    p=X[y,x]; a=X[y-dy*8,x-dx*8]; v=(p-a)/8; m=np.cross(X[y-4*abs(dy)-2*abs(dx)-2,x]*0+X[min(y+3,239) if st[min(y+3,239),x] else y-3,x]-X[y-6 if st[y-6,x] else y,x] if False else np.nanmean(np.diff(X[max(y-10,0):y+10,x],axis=0),0),np.nanmean(np.diff(X[y,max(x-10,0):x+10],axis=0),0)); m/=np.linalg.norm(m)
    print(name,'cell',y,x,'pos',p.round())
    for t in(-6,0,2,4,6,10,15,25):
        q=p+v*t; P=np.clip(q+off[:,None]*m,1,np.array(S.shape)-3); s=S.sample(P[None])[0]; g=C.sample(P[None])[0]; pk=[int(off[i]) for i in range(1,80) if s[i]>60 and s[i]>=s[i-1] and s[i]>s[i+1]]; print('   steps out',t,'pos',q.round().astype(int),'crests at',pk[:8],'CT mean',g.mean().round(),'share empty',(g==0).mean().round(2))
yy,xx=np.nonzero(st==1); mc=int(np.median(xx)); mr=int(np.median(yy)); col=np.flatnonzero(st[:,mc]==1); row=np.flatnonzero(st[mr]==1)
edge('top',col.min(),mc,-1,0); edge('bottom',col.max(),mc,1,0); edge('left',mr,row.min(),0,-1); edge('right',mr,row.max(),0,1)
