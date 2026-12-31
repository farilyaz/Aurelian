import numpy as np
def prof(v,sel=None):
    a=np.asarray(v[:, ::9, ::9]).astype('f4'); m=(a>0).all(0) if sel is None else sel; return a[:,m].mean(1)
c=prof(np.load('ctl/w047.npy',mmap_mode='r')); c=c/c.max(); print('control 9.4um, offset from centre (um):'); print(' '.join(f'{int((i-14)*9.362)}:{x:.2f}' for i,x in enumerate(c)))
c2=prof(np.load('ctl/w047_24.npy',mmap_mode='r')); c2=c2/c2.max(); print('control 2.4um:',' '.join(f'{int((i-54)*2.4)}:{c2[i]:.2f}' for i in range(0,109,6)))
for k in ('20250925223153537','20251005230830031','20250930104534929','20251005230830030','20251005231446965'):
    v=np.load(f'rs/{k}.npy',mmap_mode='r'); g=np.kron(np.load(f'os/good_{k}.npy'),np.ones((80,80),bool))[:v.shape[1],:v.shape[2]]; s=np.zeros(v.shape[1:],bool); s[:g.shape[0],:g.shape[1]]=g; s=s[::9,::9]; p=prof(v,s); p/=p.max(); print(k[-9:],' '.join(f'{int((i-10)*9.612)}:{x:.2f}' for i,x in enumerate(p)))
    # local best sheet centre: per-block offset where profile peaks
    a=np.asarray(v[:,::4,::4]).astype('f4'); H,W=a.shape[1]//20*20,a.shape[2]//20*20; b=a[:,:H,:W].reshape(21,H//20,20,W//20,20).mean((2,4)); gg=g[::4,::4]; gg=gg[:gg.shape[0]//20*20,:gg.shape[1]//20*20]; gg=gg.reshape(gg.shape[0]//20,20,gg.shape[1]//20,20).mean((1,3))>.9; b=b[:,:gg.shape[0],:gg.shape[1]][:,gg]; q=np.percentile(b.argmax(0)-10,[10,50,90])*9.6; print('    local peak depth um 10/50/90%:',q.round())
