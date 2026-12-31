# read ink on a grown sheet: growink.py GRFILE CTPATH OUT [KEY for outward direction]  -> gi/OUT.npz (f,r,g at full size), gi/OUT_X.npy
import contextlib,io,sys,os,time
from inkrun import *
import render as RR
from shard import SVol
from scipy.ndimage import binary_closing,gaussian_filter,binary_dilation
gf,ct,out=sys.argv[1:4]; z=np.load(gf); X=z['X'].astype('f8'); st=z['st']; good=z['good']|z['start']; keep=binary_closing(np.pad(good,6),iterations=4)[6:-6,6:-6]
ok=(st>0)&good; w=gaussian_filter(ok.astype('f8'),2.5); F=np.stack([gaussian_filter(np.where(ok,X[...,c],0),2.5)/np.maximum(w,1e-9) for c in range(3)],-1); Y=np.where((ok)[...,None],X,F)  # small holes only
ws=gaussian_filter(ok.astype('f8'),1.); sm=np.stack([gaussian_filter(np.where(ok,X[...,c],0),1.)/np.maximum(ws,1e-9) for c in range(3)],-1); inner=ok&(gaussian_filter(ok.astype('f8'),1.)>.97); Y[inner]=sm[inner]; Y[~(keep&(w>.05))]=np.nan
r,c=np.nonzero(np.isfinite(Y[...,0])); a,b=(r.min(),r.max()+1),(c.min(),c.max()+1); Y=Y[a[0]:a[1],b[0]:b[1]]; N=RR.normals(Y); mn=np.nanmean(N,(0,1)); sign=-1
if len(sys.argv)>4: n0=np.nanmean(np.load(f'st/{sys.argv[4]}_N.npy'),(0,1)); sign=-1 if mn@n0>0 else 1
V=SVol(ct,lvl=0,cap=900,n=32); vs=V.sample; lim=np.array(V.shape)-3; V.sample=lambda P: vs(np.clip(P,1,lim)); t=time.time(); fn=f'gi/{out}_v.npy'; RR.render(V,Y,half=10,up=20,out=fn,sign=sign); print(out,'grid',Y.shape,'rendered',round(time.time()-t),'s MB',V.bytes//10**6,flush=True)
v=np.load(fn,mmap_mode='r'); torch.mps.set_per_process_memory_fraction(.3)
with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
K=dict(P=256,stride=128,bs=2,start=2); f=infer(m,v,**K); torch.mps.empty_cache(); q=infer(m,v,rev=True,**K); u8=lambda a:(np.clip(a,0,1)*255).astype('u1'); np.savez_compressed(f'gi/{out}.npz',f=u8(f),r=u8(q),g=np.asarray(v[8:13]).mean(0).astype('u1'),X=Y.astype('f4'),start=z['start'][a[0]:a[1],b[0]:b[1]],good=good[a[0]:a[1],b[0]:b[1]]); os.remove(fn); print(out,'done',round(time.time()-t),'s',flush=True)
