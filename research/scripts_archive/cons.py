from inkrun import *
import glob,os
m=load()
while True:
    F=sorted(glob.glob('r1203/*.ok'),key=os.path.getmtime)
    if not F:
        if os.path.exists('r1203/DONE'): break
        time.sleep(3); continue
    k=F[0][6:-3]; v=np.load(f'r1203/{k}.npy',mmap_mode='r'); t=time.time(); f=infer(m,v); r=infer(m,v,rev=True); g=np.asarray(v[10:15]).mean(0).astype('u1')
    np.savez_compressed(f'o1203/{k}.npz',f=f.astype('f2'),r=r.astype('f2'),g=g); x=f>0; print(k,'s',round(time.time()-t),'share>.6 fwd',round(float((f[x]>.6).mean()),4),'back',round(float((r[x]>.6).mean()),4),flush=True)
    del v; os.remove(f'r1203/{k}.npy'); os.remove(F[0])
