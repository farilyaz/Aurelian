from inkrun import *
import glob,os
A=load(); Bm=load(R+'model/s42_20k.pth')
while True:
    F=[f for f in sorted(glob.glob('rs/*.ok'),key=os.path.getmtime) if not os.path.exists('os/'+f[3:-3]+'.npz')]
    if not F:
        if os.path.exists('rs/DONE'): break
        time.sleep(3); continue
    k=F[0][3:-3]; v=np.load(f'rs/{k}.npy',mmap_mode='r'); t=time.time(); f=infer(A,v); r=infer(A,v,rev=True); b=infer(Bm,v); g=np.asarray(v[8:13]).mean(0).astype('u1')
    np.savez_compressed(f'os/{k}.npz',f=f.astype('f2'),r=r.astype('f2'),b=b.astype('f2'),g=g); x=f>0; print(k,'s',round(time.time()-t),'fwd',round(float((f[x]>.6).mean()),4),'back',round(float((r[x]>.6).mean()),4),'seed42',round(float((b[x]>.6).mean()),4),'seeds agree',round(float(np.corrcoef(f[x][::7],b[x][::7])[0,1]),3),'fwd~back',round(float(np.corrcoef(f[x][::7],r[x][::7])[0,1]),3),flush=True)
