# faint-ink test: weaken known ink step by step and see when the detector loses it. faint.py KEY (e.g. 1447_0N)
import sys; KEY=sys.argv[1]; sys.argv=[sys.argv[0],KEY]
import numpy as np,contextlib,io
from inkrun import *
import sweep as W
from scipy.ndimage import map_coordinates,gaussian_filter,label,binary_dilation,find_objects
from scipy.stats import rankdata
k=KEY+'s'; q=8; rng=np.random.default_rng(1); K=dict(P=256,stride=128,bs=2); torch.mps.set_per_process_memory_fraction(.3)
W.q=q; W.Mp=np.load(f'st/{k}_sh.npy'); W.S=np.load(f'st/{KEY}.npy',mmap_mode='r'); W.mk=np.load(f'st/{k}_mask.npy'); W.D,W.H,W.W=W.S.shape; W.h,W.w=W.mk.shape; W.hc,W.wc=W.h*q,W.w*q
Z=np.load(f's4/{k}_truth.npz'); T,best=Z['T'],Z['best']; h,w=W.h,W.w; CLEAN=np.nanpercentile(T[best<3],10)+10
def auc(s,y): r=rankdata(s); n=y.sum(); return float((r[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
pool=lambda a:a[:h*q,:w*q].reshape(h,q,w,q).mean((1,3))
with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
def run(v): r=infer(m,np.clip(v,0,255).astype('u1'),start=2,**K); torch.mps.empty_cache(); return r
def shifts(M,free):  # each blob of M gets a shift onto ink-free papyrus; blobs without one are split, then dropped
    L,n=label(M,np.ones((3,3))); out=[]; drop=np.zeros_like(M)
    def find(yy,xx):
        for _ in range(4000):
            dy,dx=rng.integers(-90,91,2); y,x=yy+dy,xx+dx
            if y.min()>=0 and x.min()>=0 and y.max()<h and x.max()<w and free[y,x].all(): return dy,dx
    for l in range(1,n+1):
        yy,xx=np.nonzero(L==l); s=find(yy,xx)
        if s: out.append((yy,xx,*s)); continue
        for by in np.unique(yy//10):
            for bx in np.unique(xx//10):
                b=(yy//10==by)&(xx//10==bx)
                if b.any():
                    s=find(yy[b],xx[b])
                    if s: out.append((yy[b],xx[b],*s))
                    else: drop[yy[b],xx[b]]=True
    return out,drop
def donor(v,sh):  # papyrus copied from the shifted places; soft edges
    d=v.copy(); a=np.zeros((h,w),'f4')
    for yy,xx,dy,dx in sh:
        for y,x in zip(yy,xx): d[:,y*q:y*q+q,x*q:x*q+q]=v[:,(y+dy)*q:(y+dy)*q+q,(x+dx)*q:(x+dx)*q+q]
        a[yy,xx]=1
    return d,gaussian_filter(np.kron(a,np.ones((q,q),'f4')),4)
def blend(v,d,a,s):  # strength s of the original; local means mixed in proportion, texture mixed so its strength is kept
    lm=lambda t:np.stack([gaussian_filter(x,12) for x in t]); mv,md=lm(v),lm(d); b=s*mv+(1-s)*md+s*(v-mv)+np.sqrt(1-s*s)*(d-md); return v*(1-a)+b*a
out={}
for i in range(len(T)):
    t=T[i]; on=best[i]<3; ink=np.nan_to_num(t)>110
    if (on&ink).sum()<400: continue
    v=W.layers(i,half=10).astype('f4'); pap=pool(v[10])>0; base=run(v); p0=pool(base); M=binary_dilation(ink&on,iterations=2)&pap; free=on&pap&(np.nan_to_num(t,nan=255)<CLEAN)&~binary_dilation(ink,iterations=2); sh,drop=shifts(M,free)
    neg=free&~binary_dilation(M,iterations=2); pos=ink&on&pap&~binary_dilation(drop,iterations=1)
    if pos.sum()<300 or neg.sum()<1500: print(k,i,'too little usable known ink',pos.sum(),neg.sum(),flush=True); continue
    sel=pos|neg; sc=lambda f:auc(pool(f)[sel],pos[sel]); b0=sc(base)
    print(f'{k} sheet {i} ink cells {pos.sum()} clean cells {neg.sum()} dropped {drop.sum()/M.sum():.2f} baseline AUC {b0:.3f}',flush=True)
    if b0<.8: print('  baseline below 0.80, sheet not used',flush=True); continue
    d,a=donor(v,sh); r=dict(full=base); L=[]
    for s in (.8,.6,.4,.2,0.): f=run(blend(v,d,a,s)); r[f's{int(s*100)}']=f; L.append(f'{s:.1f}:{sc(f):.3f}/{(pool(f)[pos]>.6).mean():.2f}')
    print('  strength AUC/share of ink still bright  1.0:%.3f/%.2f '%(b0,(p0[pos]>.6).mean())+' '.join(L),flush=True)
    # sham: the same cut-and-blend on papyrus with no ink must not create ink
    MS=np.zeros((h,w),bool)
    for yy,xx,dy,dx in sh: MS[yy+dy,xx+dx]=True
    s2,dr2=shifts(MS,free&~MS); MS&=~dr2; d2,a2=donor(v,s2); f=run(v*(1-a2)+d2*a2); r['sham']=f; print(f'  sham on {MS.sum()} clean cells: bright share before {(p0[MS]>.6).mean():.3f} after {(pool(f)[MS]>.6).mean():.3f}',flush=True)
    L=[]
    for g in (.7,1.,1.5,2.,3.): f=run(gaussian_filter(v,g)*(v>0)); r[f'b{int(g*10)}']=f; L.append(f'{g}:{sc(f):.3f}')
    print('  blur (voxels) '+' '.join(L),flush=True); L=[]; sd=np.std((v[10]-gaussian_filter(v[10],12))[v[10]>0])
    for g in (.5,1.,2.,3.): f=run(np.where(v>0,np.clip(v+rng.normal(0,g*sd,v.shape),1,255),0)); r[f'n{int(g*10)}']=f; L.append(f'{g}:{sc(f):.3f}')
    print('  noise (x papyrus texture) '+' '.join(L),flush=True)
    np.savez_compressed(f'faint/{k}_{i:02d}.npz',pos=pos,neg=neg,**{a_:(np.clip(b_,0,1)*255).astype('u1') for a_,b_ in r.items()})
print('DONE',k,flush=True)
