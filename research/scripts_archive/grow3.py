# follow one sheet outwards from a searched spot, bending with it: grow.py KEY SHEET VOLID SAMPLE [H W]  -> gr/KEY_ii.npz (X zyx grid, 20 voxels a step; st 1 on a prediction crest, 2 bridged)
import sys,time,numpy as np
from shard import *
from join0 import P
from scipy.ndimage import map_coordinates,label,gaussian_filter1d,binary_dilation
k,si,vid,s=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]; GH,GW=(int(sys.argv[5]),int(sys.argv[6])) if len(sys.argv)>6 else (240,300)
V=SVol(f'{s}/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/',lvl=0,cap=2500,n=32); lim=np.array(V.shape)-3; t0=time.time()
if k.startswith('TR:'):
    _,tf,r0,c0,k=k.split(':'); r0,c0=int(r0),int(c0); X0=np.load(tf)[r0:r0+62,c0:c0+72].astype(float); u0=np.isfinite(X0).all(-1); L,n=label(u0); u0=L==1+int(np.argmax([(L==i+1).sum() for i in range(n)])); cy,cx=31,36
else:
    PA,U=P(k); p,u=PA[si],U[si]; h,w=u.shape; ri=(np.arange(2,int(h*8/20)-1)*20-3.5)/8; ci=(np.arange(2,int(w*8/20)-1)*20-3.5)/8; C=np.meshgrid(ri,ci,indexing='ij'); X0=np.stack([map_coordinates(p[...,a],C,order=1) for a in range(3)],-1); u0=map_coordinates(u.astype('f4'),C,order=1)>.99
    L,n=label(u0); cy,cx=u0.shape[0]//2,u0.shape[1]//2; sz=[(L==i+1).sum() for i in range(n)]; u0=L==1+int(np.argmax(sz));
X=np.full((GH,GW,3),np.nan); st=np.zeros((GH,GW),'i1'); age=np.zeros((GH,GW),'i2'); oy,ox=GH//2-cy,GW//2-cx; X[oy:oy+u0.shape[0],ox:ox+u0.shape[1]][u0]=X0[u0]; st[oy:oy+u0.shape[0],ox:ox+u0.shape[1]][u0]=1; print(k,si,'start cells',u0.sum(),flush=True); start=st==1
W=5; dy,dx=np.mgrid[-W:W+1,-W:W+1]; dy,dx=dy.ravel(),dx.ravel(); wt=np.exp(-(dy**2+dx**2)/(2*2.5**2)); A=np.stack([np.ones_like(dy),dy,dx,dy*dy,dy*dx,dx*dx],-1).astype(float); off=np.arange(-12,13)
def cnt(m,r):  # filled cells in the (2r+1) square
    c=np.pad(np.cumsum(np.cumsum(np.pad(m.astype(int),r),0),1),((1,0),(1,0))); q=2*r+1; return c[q:,q:]-c[:-q,q:]-c[q:,:-q]+c[:-q,:-q]
def fit(y,x):
    Y=y[:,None]+dy; Z=x[:,None]+dx; ok=(Y>=0)&(Y<GH)&(Z>=0)&(Z<GW); Y,Z=np.clip(Y,0,GH-1),np.clip(Z,0,GW-1); f=ok&(st[Y,Z]>0); wg=wt*f*np.where(st[Y,Z]==2,.3,1); v=np.where(f[...,None],X[Y,Z],0); M=np.einsum('ni,ia,ib->nab',wg,A,A); few=f.sum(1)<30; M+=np.diag([1e-6,1e-6,1e-6,.5,.5,.5])[None]+few[:,None,None]*np.diag([0,0,0,1e4,1e4,1e4]); return np.linalg.solve(M,np.einsum('ni,ia,nic->nac',wg,A,v))
def prof(q,m):
    Z=np.clip(q[:,None]+off[None,:,None]*m[:,None],1,lim).reshape(-1,3); f_=np.floor(Z).astype(int); K=np.unique(np.concatenate([(f_+d)//V.c for d in((0,0,0),(1,1,1),(0,0,1),(0,1,0),(1,0,0),(0,1,1),(1,0,1),(1,1,0))]),axis=0); V.ensure([tuple(map(int,c)) for c in K])
    out=np.zeros((len(q),len(off)),'f4'); g=(q//96).astype(int); key=g[:,0]*10**8+g[:,1]*10**4+g[:,2]
    for a in np.unique(key): i=np.flatnonzero(key==a); out[i]=V.sample(np.clip(q[i][:,None]+off[None,:,None]*m[i][:,None],1,lim))
    return out
dead=np.zeros((GH,GW),'i1')
for it in range(400):
    f=st>0; fr=(~f)&(dead<3)&binary_dilation(f)&(cnt(f,2)>=6)&(cnt(st==1,3)>=8)&(cnt(st==1,3)>=.75*cnt(f,3)); y,x=np.nonzero(fr)
    if not len(y): break
    B=fit(y,x); q=B[:,0]; m=np.cross(B[:,1],B[:,2]); m/=np.linalg.norm(m,axis=1,keepdims=True)+1e-9; nq=np.zeros_like(q); nc=np.zeros(len(y)); e1=B[:,1]/np.linalg.norm(B[:,1],axis=1,keepdims=True); e2=np.cross(m,e1); e2*=np.sign((e2*B[:,2]).sum(1))[:,None]; g1,g2=[np.clip(np.linalg.norm(B[:,i],axis=1),18,22)[:,None] for i in(1,2)]
    for a_ in(-1,0,1):
        for b_ in(-1,0,1):
            if not(a_ or b_): continue
            Y,Z=np.clip(y+a_,0,GH-1),np.clip(x+b_,0,GW-1); g=st[Y,Z]>0; nq[g]+=X[Y[g],Z[g]]-a_*g1[g]*e1[g]-b_*g2[g]*e2[g]; nc[g]+=1
    dl=np.where(nc[:,None]>0,nq/np.maximum(nc,1)[:,None]-q,0); dl-=(dl*m).sum(1)[:,None]*m; nn_=np.linalg.norm(dl,axis=1,keepdims=True); q=q+dl*np.minimum(1,6/(nn_+1e-9)); inb=((q>15)&(q<lim-15)).all(1); s1,s2=[np.linalg.norm(B[:,i],axis=1) for i in(1,2)]; okg=inb&(s1>11)&(s1<33)&(s2>11)&(s2<33); y,x,q,m=y[okg],x[okg],q[okg],m[okg]; dead[fr]+=1
    if not len(y): continue
    pr=gaussian_filter1d(prof(q,m),.8,axis=1); pk=np.zeros_like(pr,bool); pk[:,1:-1]=(pr[:,1:-1]>=pr[:,:-2])&(pr[:,1:-1]>pr[:,2:])&(pr[:,1:-1]>60); d=np.where(pk,np.abs(off)[None],99.); a=d.argmin(1); d1=d.min(1); d2=np.sort(d,1)[:,1]; good=(d1<=5)&(d2-d1>=3)
    o=off[a].astype(float); i=np.flatnonzero(good); l,c,r=pr[i,a[i]-1],pr[i,a[i]],pr[i,a[i]+1]; o[i]+=.5*(l-r)/np.minimum(l-2*c+r,-1e-3); X[y[good],x[good]]=q[good]+o[good][:,None]*m[good]; st[y[good],x[good]]=1; age[y[good],x[good]]=0
    b=np.flatnonzero(~good&(d1>5)|(~good&(d2-d1<3))); ag=np.array([age[max(0,yy-1):yy+2,max(0,xx-1):xx+2][st[max(0,yy-1):yy+2,max(0,xx-1):xx+2]>0].min(initial=9) for yy,xx in zip(y[b],x[b])])+1; b=b[ag<=3]; ag=ag[ag<=3]; X[y[b],x[b]]=q[b]; st[y[b],x[b]]=2; age[y[b],x[b]]=ag
    if it%10==9:  # drop points that stand off the local curve
        y,x=np.nonzero((st==1)&~start); R=fit(y,x); m=np.cross(R[:,1],R[:,2]); m/=np.linalg.norm(m,axis=1,keepdims=True)+1e-9; e=np.abs(((X[y,x]-R[:,0])*m).sum(1)); z=e>2.5; X[y[z],x[z]]=np.nan; st[y[z],x[z]]=0; dead[y[z],x[z]]=2
        if it%40==39: print(it+1,'cells',int((st==1).sum()),'bridged',int((st==2).sum()),round(time.time()-t0),'s MB',V.bytes//10**6,flush=True)
sup=(cnt(st==1,4)>=.85*np.maximum(cnt(st>0,4),1))&(cnt(st>0,4)>=30); good=sup&(st>0); from scipy.ndimage import binary_opening; good=binary_opening(good,iterations=2); L,n=label(good); c=np.bincount(L.ravel(),minlength=2); c[0]=0; good=L==c.argmax(); np.savez_compressed(f'gr/{k}_{si:02d}.npz',X=X.astype('f4'),st=st,start=start,good=good); print(k,si,'DONE',it,'cells',int((st==1).sum()),'bridged',int((st==2).sum()),round(time.time()-t0),'s MB',V.bytes//10**6,flush=True)
