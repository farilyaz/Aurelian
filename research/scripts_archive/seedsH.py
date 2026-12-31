# find flat, well-layered patches in a scroll with no trace. usage: seeds.py SAMPLE [zfrac]
import sys,json,time
from shard import *
from scipy.ndimage import gaussian_filter
m=json.load(open('meta/all.json'))['samples']; s=sys.argv[1]; zf=[float(x) for x in sys.argv[2:]] or [.35,.5,.65]
p=[d['origins'][0]['path'] for v in m[s]['volumes'].values() for d in v['data'] if d['type']=='ome-zarr-vcd3d' and (v['properties'].get('pixel_size_um') or 0)>7 and (v['properties'].get('pixel_size_um') or 0)<12 and '-pag' not in d['origins'][0]['path']][0]
V=SVol(p,lvl=2,n=24); sh=np.array(V.shape); print(s,p,sh,flush=True); E=V.c; out=[]; st=4
for zc in zf:
    t=time.time(); a0=int(zc*sh[0])//E-1; nz=4; n=[nz*E//st,(-(-sh[1]//E))*E//st,(-(-sh[2]//E))*E//st]; J=np.zeros((6,*n),'f4'); den=np.zeros(n,'f4'); K={}; q=E//st
    def tile(yx):
        y,x=yx; cs=[(a0+i,y+j,x+k) for i in range(nz) for j in(-1,0,1) for k in(-1,0,1)]; B=np.zeros((nz*E,3*E,3*E),'u1')
        for c in cs:
            if min(c)<0 or c[1]*E>=sh[1] or c[2]*E>=sh[2]: continue
            r=K.get(c)
            if r is not None: B[(c[0]-a0)*E:(c[0]-a0+1)*E,(c[1]-y+1)*E:(c[1]-y+2)*E,(c[2]-x+1)*E:(c[2]-x+2)*E]=r
        if not B[:,E:2*E,E:2*E].any(): return
        a=B[:,E-20:2*E+20,E-20:2*E+20].astype('f4'); w=(a>0).astype('f4'); a=gaussian_filter(np.where(a>0,a,60),.8); g=np.gradient(a); sl=(slice(2,None,st),slice(22,22+E,st),slice(22,22+E,st))
        for u,(i,j) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))): J[u,:,y*q:y*q+q,x*q:x*q+q]=gaussian_filter(g[i]*g[j]*w,5)[sl]
        den[:,y*q:y*q+q,x*q:x*q+q]=gaussian_filter(w,5)[sl]
    ny,nx=n[1]//q,n[2]//q
    def load(y):
        cs=[(a0+i,y,x) for i in range(nz) for x in range(nx)]
        for c,a in zip(cs,V.ex.map(V.one,cs)): K[c]=a
    load(0)
    for y in range(ny):
        if y+1<ny: load(y+1)
        for x in range(nx): tile((y,x))
        for c in [c for c in K if c[1]<y]: del K[c]
    K.clear()
    M=np.stack([J[[0,1,2]],J[[1,3,4]],J[[2,4,5]]]).transpose(2,3,4,0,1); ok=den>.9; w,v=np.linalg.eigh(M[ok]); N=np.zeros((*n,3),'f4'); C=np.zeros(n,'f4'); N[ok]=v[...,2]; C[ok]=(w[:,2]-w[:,1])/(w.sum(1)+1e-6)*np.minimum(1,w.sum(1)/np.median(w.sum(1)))
    yc,xc=[np.average(np.arange(n[i]),weights=ok.sum(tuple(j for j in range(3) if j!=i))) for i in(1,2)]
    # patch score: mean over 14x10 mm tangent plate (|t1|<7 along the turn, |z|<5), thick 1.6 mm, of coherence*cos^4(angle to seed normal)
    mm=1000/9.362/4/st; zi=n[0]//2; rng_=np.random.default_rng(0); cand=np.argwhere(C[zi]>.35); cand=cand[rng_.permutation(len(cand))[:3000]]; uu,zz,tt=np.meshgrid(np.linspace(-6,6,9),np.linspace(-4,4,5),np.linspace(-.8,.8,3),indexing='ij'); R=[]
    for y,x in cand:
        nr=N[zi,y,x]; nr=nr*np.sign(nr[1]*(y-yc)+nr[2]*(x-xc)); t1=np.cross(nr,[1,0,0]); t1/=np.linalg.norm(t1)+1e-9; t2=np.cross(t1,nr); P=np.array([zi,y,x])+mm*(uu[...,None]*t1+zz[...,None]*t2+tt[...,None]*nr); I=np.rint(P).astype(int); g=((I>=0)&(I<n)).all(-1); I=np.clip(I,0,np.array(n)-1); cc=C[tuple(I.reshape(-1,3).T)].reshape(g.shape)*g; dt=np.abs(N[tuple(I.reshape(-1,3).T)]@nr).reshape(g.shape); R.append((float((cc*dt**4).mean()),y,x,nr,t1,t2))
    R.sort(key=lambda r:-r[0]); keep=[]
    for r in R:
        if all(np.hypot(r[1]-k_[1],(r[2]-k_[2]))>5*mm for k_ in keep): keep.append(r)
        if len(keep)==4: break
    for r in keep: out.append(dict(score=r[0],c=[float((a0*E+zi*st+2)*4+1.5),float((r[1]*st+2)*4+1.5),float((r[2]*st+2)*4+1.5)],n=r[3].tolist(),t1=r[4].tolist(),t2=r[5].tolist())); print(round(zc,2),'score',round(r[0],3),'centre',[int(q) for q in out[-1]['c']],'n',np.round(r[3],2),flush=True)
    print('slab',round(time.time()-t),'s MB',V.bytes//10**6,flush=True)
out.sort(key=lambda d:-d['score']); json.dump(dict(path=p,seeds=out),open(f'seeds_{s}H.json','w'))
