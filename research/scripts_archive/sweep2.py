# both models on a sharp stack: ink_9um seed43 + seed42 (validated on pooled 2.4 um data) and argus; saved to ss/
import sys; from sweep import *
os.makedirs('ss',exist_ok=True)
if __name__=='__main__':
    torch.mps.set_per_process_memory_fraction(.35); m1,m2,m3=load(),load(R+'model/s42_20k.pth'),load(R+'dl_argus/argus-v2.pth'); u=lambda x:(np.clip(x,0,1)*255).astype('u1')
    for l in [109,104,114,69,74,154,159,139]+list(range(14,D-13,5)):
        fn=f'ss/{k}_{l:03d}.npz'
        if os.path.exists(fn): continue
        t=time.time(); torch.mps.empty_cache(); v=layers(l); f=infer(m1,v,start=0,bs=6); g=infer(m2,v,start=0,bs=6); a=infer(m3,v,start=0,**K); r=infer(m1,v,start=0,rev=True,bs=6); np.savez_compressed(fn,f=u(f),f2=u(g),a=u(a),r=u(r),g=v[6:11].mean(0).astype('u1'))
        ok=v[8]>0; c=lambda x,y:round(float(np.corrcoef(x[ok][::7],y[ok][::7])[0,1]),2); q=np.load(f'sa/{k[1:]}_{l:03d}.npz')['f']/255.; print(l,'share',round(float((f[ok]>.6).mean()),4),'back',round(float((r[ok]>.6).mean()),4),'| corr s43-s42',c(f,g),'s43-argus sharp',c(f,a),'argus sharp-coarse',c(a,q),'s43 sharp-argus coarse',c(f,q),'s',round(time.time()-t),flush=True)
