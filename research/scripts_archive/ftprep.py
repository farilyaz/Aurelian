# cache flattened sheets and the original detector's own full-strength maps, training scrolls only
import sys; sys.argv=[sys.argv[0],'x']
import contextlib,io,os
from inkrun import *
import sweep as W
torch.mps.set_per_process_memory_fraction(.3); K=dict(P=256,stride=128,bs=2)
with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
for KEY in('0841_0N','0139_2H'):
    k=KEY+'s'; W.q=8; W.Mp=np.load(f'st/{k}_sh.npy'); W.S=np.load(f'st/{KEY}.npy',mmap_mode='r'); W.mk=np.load(f'st/{k}_mask.npy'); W.D,W.H,W.W=W.S.shape; W.h,W.w=W.mk.shape; W.hc,W.wc=W.h*8,W.w*8
    for i in range(len(W.Mp)):
        if os.path.exists(f'ft/{k}_{i:02d}_t.npy'): continue
        v=W.layers(i,half=10); f=infer(m,v,start=2,**K); torch.mps.empty_cache(); np.save(f'ft/{k}_{i:02d}_v.npy',v); np.save(f'ft/{k}_{i:02d}_t.npy',f.astype('f2')); print(k,i,'ink share',round(float((f>.5).mean()),3),flush=True)
