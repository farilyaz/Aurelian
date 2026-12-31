# extend a whole stack of sheets at once from ONE point: bundle.py NAME VOLID SAMPLE z,y,x nz,ny,nx upz,upy,upx [H W] -> bg/NAME.npz (X grid 20 voxels a step, st 1 on a crest / 2 bridged)
# each window is bent along the sheet found so far; dips of ALL sheets in +-60 layers are solved together; no ink used
import sys,time,numpy as np
from shard import *
from scipy.ndimage import map_coordinates,gaussian_filter,gaussian_filter1d,uniform_filter,label,binary_opening,distance_transform_edt,binary_dilation
from scipy.sparse import diags,coo_matrix
from scipy.sparse.linalg import cg
import warnings; warnings.filterwarnings('ignore')
HF=60; CMIN=.4; D=2*HF+1; WH,WW=56,64; q=2; h,w=WH*q,WW*q; yy,xx=np.mgrid[:h,:w]; Y3,X3=np.broadcast_to(yy,(D,h,w)),np.broadcast_to(xx,(D,h,w))
idx=np.arange(h*w).reshape(h,w); E=np.r_[np.c_[idx[:,:-1].ravel(),idx[:,1:].ravel()],np.c_[idx[:-1].ravel(),idx[1:].ravel()]]; ne=len(E); G=coo_matrix((np.r_[-np.ones(ne),np.ones(ne)],(np.r_[np.arange(ne),np.arange(ne)],np.r_[E[:,0],E[:,1]])),shape=(ne,h*w)).tocsr(); HZ=np.arange(8,D-7,4)
def slopes(u,s1,sg):
    a=gaussian_filter(np.where(u<50,60,u),s1); a-=gaussian_filter(a,(12,0,0)); gz,gy,gx=np.gradient(a); J=lambda b,c:gaussian_filter(b*c,sg); zz=J(gz,gz); X_,Y_=J(gx,gx),J(gy,gy); return np.clip(-J(gz,gx)/(zz+1e-2),-3,3),np.clip(-J(gz,gy)/(zz+1e-2),-3,3),np.clip(zz/(zz+X_+Y_+1e-3),0,1)**2
def track(p,r,L0,m):
    out=[]; f=None
    for z0 in HZ:
        f=np.full((h,w),float(z0)) if f is None else f+4
        for it in range(6):
            c=[np.clip(f,0,D-1),yy,xx]; P,Q,L=[map_coordinates(a,c,order=1) for a in(p,r,L0)]; L=L*m*((f>2)&(f<D-3))+.003; b=np.r_[((P[:,:-1]+P[:,1:])/2).ravel(),((Q[:-1]+Q[1:])/2).ravel()]; wt=np.r_[np.minimum(L[:,:-1],L[:,1:]).ravel(),np.minimum(L[:-1],L[1:]).ravel()]; WG=G.multiply(wt[:,None]).tocsr(); A=(G.T@WG).tocsr()+diags(np.full(h*w,1e-6)); g,_=cg(A,WG.T@b+1e-6*z0,x0=f.ravel(),rtol=1e-3,maxiter=80); g=g.reshape(h,w); g+=z0-np.average(g,weights=m+1e-9); e=np.abs(g-f)[m].mean(); f=(f+g)/2 if it<2 else g
            if e<.2: break
        out.append(f)
    return np.maximum.accumulate(np.stack(out)+np.arange(len(HZ))[:,None,None]*1e-3,0)
def full(o):
    i=np.clip((np.arange(D)-HZ[0])/4,0,len(HZ)-1.001); a=i.astype(int); b=(i-a)[:,None,None]; ext=np.minimum(np.arange(D)-HZ[0],0)[:,None,None]+np.maximum(np.arange(D)-HZ[-1],0)[:,None,None]; return (o[a]*(1-b)+o[a+1]*b+ext).astype('f4')
def flatten(sv,m):
    v=gaussian_filter(60+140*sv/max(sv.max(),1),(.8,0,0)); M=np.broadcast_to(np.arange(D,dtype='f4')[:,None,None],v.shape).copy(); u=v
    for s1,sg in(((1.5,1.5,1.5),(6,4,4)),((1.2,1.,1.),(4,3,3)),((1.,.8,.8),(3,2,2))):
        o=full(track(*slopes(u,s1,sg),m)); M=map_coordinates(M,[np.clip(o,0,D-1),Y3,X3],order=1); u=map_coordinates(v,[np.clip(M,0,D-1),Y3,X3],order=1)
    return M,(u-60)/140*max(sv.max(),1)
def unit(a): return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-9)
def upsample(A): c=(np.arange(WH*q)-(q-1)/2)/q,(np.arange(WW*q)-(q-1)/2)/q; C=np.meshgrid(*c,indexing='ij'); return np.stack([map_coordinates(A[...,i],C,order=1,mode='nearest') for i in range(3)],-1)
class Tr:
    def __init__(s,V,p,n,up,GH,GW):
        s.V=V; s.lim=np.array(V.shape)-4; s.GH,s.GW=GH,GW; s.X=np.full((GH,GW,3),np.nan); s.st=np.zeros((GH,GW),'i1'); s.votes=np.zeros((GH,GW),'i2'); s.conf=np.full((GH,GW),np.nan,'f4'); s.nw=np.full((GH,GW),-1,'i2'); s.wi=0; n=unit(np.array(n,float)); up=np.array(up,float); up=unit(up-(up@n)*n); s.e=(up,np.cross(n,up)); s.p=np.array(p,float); s.n=n; s.t=time.time()
    def base(s,r,c):
        X=s.X[r:r+WH,c:c+WW]; k=np.isfinite(X).all(-1); R,C=np.mgrid[:WH,:WW]
        if not k.any(): a,b=np.mgrid[:WH,:WW]; return s.p+(a-WH/2)[...,None]*20*s.e[0]+(b-WW/2)[...,None]*20*s.e[1],k
        # smooth known part, quadratic continuation from the nearest band
        d,(iy,ix)=distance_transform_edt(~k,return_indices=True); u=[(R-WH/2)/20,(C-WW/2)/20]; A=np.stack([np.ones_like(u[0]),u[0],u[1],u[0]**2,u[0]*u[1],u[1]**2],-1); B=np.zeros((WH,WW,3)); W_=np.zeros((WH,WW)); dk=distance_transform_edt(k); near=binary_dilation(~k,iterations=26)&k if (~k).any() else k; sel=near if near.sum()>200 else k
        wt=np.exp(-dk[sel]/14); AA=A[sel]; reg=np.diag([1e-6]*3+[.6*len(wt)/400]*3); T=np.linalg.solve((AA*wt[:,None]).T@AA+reg,(AA*wt[:,None]).T@X[sel]); Q=A@T; F=np.where(k[...,None],np.nan_to_num(X),0); kk=k.astype(float); sm=np.stack([gaussian_filter(np.where(k,np.nan_to_num(X[...,i])-Q[...,i],0),1.5) for i in range(3)],-1)/np.maximum(gaussian_filter(kk,1.5),1e-6)[...,None]; edge=sm[iy,ix]*np.exp(-d/10)[...,None]; return Q+np.where(k[...,None],sm,edge),k
    def window(s,r,c,first=False,lim=None):
        B,k=s.base(r,c)
        nm=unit(np.cross(np.gradient(B,axis=0),np.gradient(B,axis=1))); nm=unit(np.stack([gaussian_filter(nm[...,i],3) for i in range(3)],-1)); b,n=upsample(B),unit(upsample(nm)); d=np.arange(-HF,HF+1); inb=((b>HF+4)&(b<s.lim-HF)).all(-1)
        if inb.mean()<.6: return None
        sv=np.zeros((D,h,w),'f4')
        P=lambda a,e:np.clip(b[None,a:a+16,e:e+16]+d[:,None,None,None]*n[None,a:a+16,e:e+16],1,s.lim); bl=[(a,e) for a in range(0,h,16) for e in range(0,w,16)]; need=set()
        for a,e in bl: need|=set(map(tuple,np.unique((P(a,e)[::20,::5,::5].reshape(-1,3)//s.V.c).astype(int),axis=0).tolist()))
        s.V.ensure(sorted(need))
        for a,e in bl: sv[:,a:a+16,e:e+16]=s.V.sample(P(a,e))
        m=inb&((sv>60).any(0)); 
        if lim is not None: m&=np.kron(distance_transform_edt(~k)<=lim,np.ones((q,q),bool))
        elif m.mean()<.4: return None
        M,u=flatten(sv,m); u=gaussian_filter(u,(.8,.5,.5)); kq=np.kron(k,np.ones((q,q),bool))
        if first: t0=np.zeros((h,w)); core=np.zeros((h,w),bool); core[h//2-6:h//2+6,w//2-6:w//2+6]=True
        else:
            t=((np.nan_to_num(s.X[r:r+WH,c:c+WW])-B)*nm).sum(-1); t0=np.kron(np.where(k,t,0),np.ones((q,q))); core=kq&np.kron(s.st[r:r+WH,c:c+WW]==1,np.ones((q,q),bool))
        e=np.array([np.median(np.abs(M[z][core]-HF-t0[core])) for z in range(D)]); z=int(e.argmin())
        if first:  # nearest crest to the point
            pr=gaussian_filter1d(u[:,core].mean(1),.8); pk=[i for i in range(4,D-4) if pr[i]>=pr[i-1] and pr[i]>pr[i+1] and pr[i]>40]; z=min(pk,key=lambda i:abs(np.median(M[i][core])-HF)) if pk else z
        elif e[z]>3: return None
        cc=np.full((h,w),float(z),'f4')
        if not first:  # stay on the known sheet where it is known, fade the correction beyond
            gz=np.maximum(np.gradient(M,axis=0)[z],.2); co=np.where(core,np.clip((HF+t0-M[z])/gz,-6,6),0); g=gaussian_filter(core.astype(float),3); dd=distance_transform_edt(~core); cc+=gaussian_filter(co,3)/np.maximum(g,1e-3)*np.clip(1-dd/20,0,1)*(g>1e-2)
        c0=cc.copy()
        for rr,sg in((4,4.),(3,2.5),(2,1.5)):
            o=np.arange(-rr,rr+1); v=np.stack([map_coordinates(u,[cc+x,yy,xx],order=1) for x in o]); wt=v**3; mm=wt.sum(0)+1e-3; dl=(wt*o[:,None,None]).sum(0)/mm; g=np.minimum(v.max(0)/80,1)**2*m+1e-4; cc=cc+gaussian_filter(dl*g,sg)/gaussian_filter(g,sg)
        on=(map_coordinates(u,[cc,yy,xx],order=1)>60)&m; dep=map_coordinates(M,[np.clip(cc,0,D-1),yy,xx],order=1)-HF; sup=uniform_filter(on.astype(float),9)
        # barcode check: spacing pattern of the neighbouring sheets must line up with that of the trusted part
        zz=np.arange(-34,35); pf=np.stack([map_coordinates(u,[np.clip(cc+x,0,D-1),yy,xx],order=1) for x in zz]); pf=np.stack([uniform_filter(gaussian_filter1d(pf,1.5,axis=0)[i],17) for i in range(len(zz))]); ref=np.median(pf[:,core],1); zs=lambda a:(a-a.mean(0))/(a.std(0)+1e-6); sh=np.arange(-14,15); cr=np.stack([(zs(pf[14+x:len(zz)-14+x])*zs(ref[14:-14])[:,None,None]).mean(0) for x in sh]); c00=cr[12:17].max(0); jump=(cr.max(0)-c00>.25)&(np.abs(sh[cr.argmax(0)])>=6)&(c00<.35)
        pt=b+dep[...,None]*n; dn=lambda a:a.reshape(WH,q,WW,q,*a.shape[2:]).mean((1,3)); return dn(pt),dn(on.astype(float))>=.5,dn(sup),dn(jump.astype(float))>.5,k,dn((np.abs(cc-c0)<6).astype(float))>.5,float(e[z]),float(np.median(c00[~kq])) if (~kq).any() else 1.,dn(c00)
    def add(s,r,c,o,first=False,reach=18):
        pt,on,sup,jump,k,ok,e,b,cf=o; R=slice(r,r+WH),slice(c,c+WW); X,st=s.X[R],s.st[R]; ok&=(sup>=.45)&~jump&(cf>=(-9 if first else CMIN))
        if first: a,b_=np.mgrid[:WH,:WW]; near=(abs(a-WH//2)<=18)&(abs(b_-WW//2)<=20)
        else: near=distance_transform_edt(~k)<=reach
        ed=np.zeros((WH,WW),bool); ed[2:-2,2:-2]=True; new=ok&near&~k&ed; L,n=label(new|k); 
        if first: lb=L[WH//2,WW//2] or np.bincount(L[new]).argmax(); new&=L==lb
        else: ids=np.unique(L[k]); new&=np.isin(L,ids[ids>0])
        Y=np.where((new|k)[...,None],np.where(k[...,None],X,pt),np.nan); good=s.edges(Y); new&=good; L,n=label(new|k)
        if first: lb=L[WH//2,WW//2] or (np.bincount(L[new]).argmax() if new.any() else 0); new&=(L==lb)&(lb>0)
        else: ids=np.unique(L[k]); new&=np.isin(L,ids[ids>0])
        s.conf[R][new]=cf[new]; s.nw[R][new]=s.wi; X[new]=pt[new]; st[new]=np.where(on,1,2)[new]; s.X[R],s.st[R]=X,st; return int(new.sum())
    def edges(s,Y):
        # the straight step between neighbouring cells must stay on predicted papyrus (within 2 voxels); True where most existing steps around a cell do
        k=np.isfinite(Y).all(-1); F=np.where(k[...,None],np.nan_to_num(Y),0); w=gaussian_filter(k.astype(float),1.5)+1e-6; F=np.stack([gaussian_filter(F[...,i],1.5)/w for i in range(3)],-1); N=unit(np.cross(np.gradient(F,axis=0),np.gradient(F,axis=1))); ge=np.zeros(k.shape); gn=np.zeros(k.shape); f=np.arange(1,8)/8; o=np.arange(-2,3)
        for ax in(0,1):
            a=[slice(None)]*2; b=[slice(None)]*2; a[ax]=slice(None,-1); b[ax]=slice(1,None); a,b=tuple(a),tuple(b); A,B,M=Y[a],Y[b],N[a]; g=k[a]&k[b]; e=np.zeros(g.shape); ln=np.linalg.norm(np.where(g[...,None],B-A,0),axis=-1)
            for y in range(0,g.shape[0],8):
                for x in range(0,g.shape[1],8):
                    q=(slice(y,y+8),slice(x,x+8)); h_=g[q]&(ln[q]<45)
                    if not h_.any(): continue
                    P=A[q][h_][None,None]+(B-A)[q][h_][None,None]*f[:,None,None,None]+M[q][h_][None,None]*o[None,:,None,None]; e[q][h_]=(s.V.sample(np.clip(P,1,s.lim)).max(1)>60).mean(0)
            ok=g&(e>=.85); ge[a]+=ok; ge[b]+=ok; gn[a]+=g; gn[b]+=g
        return uniform_filter(ge,3)/np.maximum(uniform_filter(gn,3),1e-6)>=.85
    def relax(s,it=30):
        # even out the grid spacing by sliding points inside the sheet only
        k=np.isfinite(s.X).all(-1); X=np.nan_to_num(s.X); 
        for _ in range(it):
            F=np.zeros_like(X); N=np.zeros(k.shape)
            for ax in(0,1):
                a=[slice(None)]*2; b=[slice(None)]*2; a[ax]=slice(None,-1); b[ax]=slice(1,None); a,b=tuple(a),tuple(b); g=k[a]&k[b]; v=X[b]-X[a]; l=np.linalg.norm(v,axis=-1,keepdims=True)+1e-6; f=np.where(g[...,None],.5*(l-20)*v/l,0); F[a]+=f; F[b]-=f; N[a]+=g; N[b]+=g
            # squareness
            a,b,c_,d=(slice(None,-1),slice(None,-1)),(slice(1,None),slice(1,None)),(slice(None,-1),slice(1,None)),(slice(1,None),slice(None,-1)); g=k[a]&k[b]&k[c_]&k[d]
            for u_,v_ in((a,b),(c_,d)):
                v=X[v_]-X[u_]; l=np.linalg.norm(v,axis=-1,keepdims=True)+1e-6; f=np.where(g[...,None],.25*(l-28.28)*v/l,0); F[u_]+=f; F[v_]-=f
            gy=np.zeros_like(X); gx=np.zeros_like(X); gy[1:-1]=np.where((k[2:]&k[:-2])[...,None],X[2:]-X[:-2],0); gx[:,1:-1]=np.where((k[:,2:]&k[:,:-2])[...,None],X[:,2:]-X[:,:-2],0); n=unit(np.cross(gy,gx)); F-=(F*n).sum(-1,keepdims=True)*n; F[(np.abs(n).sum(-1)<.5)]=0; X+=np.clip(.5*F,-1.5,1.5)*k[...,None]
        s.X=np.where(k[...,None],X,np.nan)
    def grow(s,maxw=60,log=True):
        r,c=(s.GH-WH)//2,(s.GW-WW)//2; o=s.window(r,c,True)
        if o is None: return
        s.add(r,c,o,True); s.relax(); tried={}; idle=0; dead=0
        # strongly curved places: from a small first piece, creep outward along the curve before using full windows
        for j in range(40):
            k=s.st>0; n0=int(k.sum())
            if not 20<=n0<900: break
            y,x=np.argwhere(k).mean(0); r=int(np.clip(y-WH/2,0,s.GH-WH)); c=int(np.clip(x-WW/2,0,s.GW-WW)); rc=int(np.clip(np.sqrt(n0)/3,3,12)); rc=max(2,rc>>dead); s.wi=-j-1; o=s.window(r,c,lim=rc+8); n=0 if o is None else s.add(r,c,o,reach=rc)
            if log: print('  start',j,'reach',rc,'added',n,'total',int((s.st>0).sum()),round(time.time()-s.t),'s',flush=True)
            s.relax(15); dead=0 if n>=max(8,.04*n0) else dead+1
            if dead>2: break
        for i in range(maxw):
            k=s.st>0; best=None; S=np.pad(k.astype(int).cumsum(0).cumsum(1),((1,0),(1,0))); S1=np.pad((s.st==1).astype(int).cumsum(0).cumsum(1),((1,0),(1,0)))
            fr=binary_dilation(k,iterations=12)&~k; Sf=np.pad(fr.astype(int).cumsum(0).cumsum(1),((1,0),(1,0)))
            for r in range(0,s.GH-WH+1,4):
                for c in range(0,s.GW-WW+1,4):
                    bx=lambda T:T[r+WH,c+WW]-T[r,c+WW]-T[r+WH,c]+T[r,c]; a=bx(S)/(WH*WW)
                    if a<.1 or a>.95: continue
                    v=bx(Sf)*(bx(S1)/(WH*WW))*(.35**tried.get((r//8,c//8),0))
                    if best is None or v>best[0]: best=(v,r,c)
            if best is None or best[0]<40: break
            s.wi=i+1; v,r,c=best; tried[(r//8,c//8)]=tried.get((r//8,c//8),0)+1; o=s.window(r,c); n=0
            if o is not None: n=s.add(r,c,o)
            idle=0 if n>=60 else idle+1
            if idle>=6: break
            if n<60: tried[(r//8,c//8)]+=1
            else: s.relax(15)
            if log: print(i,'window',r,c,'added',n,'fit',None if o is None else (round(o[6],1),round(o[7],2)),'total',int((s.st>0).sum()),round(time.time()-s.t),'s',flush=True)
def volume(s,vid): return SVol(f'{s}/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/',lvl=0,cap=2500,n=32)
if __name__=='__main__':
    nm,vid,s=sys.argv[1:4]; p,n,u=[np.array(list(map(float,a.split(',')))) for a in sys.argv[4:7]]; T=Tr(volume(s,vid),p,n,u,160,190); T.grow(int(sys.argv[7]) if len(sys.argv)>7 else 60); np.savez_compressed(f'bg/{nm}.npz',X=T.X.astype('f4'),st=T.st,p=p,conf=T.conf,nw=T.nw); print(nm,'DONE cells',int((T.st==1).sum()),'bridged',int((T.st==2).sum()),round(time.time()-T.t),'s MB',T.V.bytes//10**6)
