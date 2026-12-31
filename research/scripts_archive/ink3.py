# argus-v3 on every snapped sheet: ink3.py KEYs   -> s3/KEY_ii.npz (f mean of 3 depth windows, r reversed, g mean brightness)
import sys,time,os
ks=sys.argv[1:]; os.makedirs('s3',exist_ok=True)
from inkrun import *
import sweep as W
W.q=8; torch.mps.set_per_process_memory_fraction(.3); import contextlib,io; exec('with contextlib.redirect_stdout(io.StringIO()): m=load(R+"dl_argus3/argus-v3.pth")'); K=dict(P=256,stride=128,bs=2)
for k in ks:
    W.Mp=np.load(f'st/{k}_sh.npy') if os.path.exists(f'st/{k}_sh.npy') and '--old' not in ks else np.load(f'st/{k}_map.npy',mmap_mode='r'); b=k if os.path.exists(f'st/{k}.npy') else k[:-1]; W.S=np.load(f'st/{b}.npy',mmap_mode='r'); W.mk=np.load(f'st/{k}_mask.npy'); W.D,W.H,W.W=W.S.shape; W.h,W.w=W.mk.shape; W.hc,W.wc=W.h*8,W.w*8; n=len(W.Mp)
    for i in range(n):
        fn=f's3/{k}_{i:02d}.npz'
        if os.path.exists(fn): continue
        for a in range(3):
            try:
                t=time.time(); torch.mps.empty_cache(); v=W.layers(i,half=10); f=sum(infer(m,v,start=s,**K) for s in(0,2,4))/3; r=infer(m,v,start=2,rev=True,**K); break
            except RuntimeError as e: print('retry',str(e)[:80],flush=True); time.sleep(5)
        ok=(v[10]>0)&(f>0); np.savez_compressed(fn,f=(np.clip(f,0,1)*255).astype('u1'),r=(np.clip(r,0,1)*255).astype('u1'),g=v[8:13].mean(0).astype('u1')); print(k,i,'>.6 fwd',round(float((f[ok]>.6).mean()),4),'back',round(float((r[ok]>.6).mean()),4),'s',round(time.time()-t),flush=True)
