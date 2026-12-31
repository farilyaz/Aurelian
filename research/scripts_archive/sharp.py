# how sharp and how strong is the papyrus texture, on usable papyrus only: unread vs readable scrolls (exploratory)
import sys; sys.argv=[sys.argv[0],'x']; import numpy as np,glob,os
from scipy.ndimage import gaussian_filter,map_coordinates
def usable(k):
    S=np.load(f'st/{k}_sh.npy'); sv=np.load(f'st/{k[:-1]}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]; u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk; g=np.diff(S,axis=0)>=6; u[1:]&=g; u[:-1]&=g; return u
def feat(g,U):
    g=g.astype('f4'); b=lambda s:gaussian_filter(g,s); f1=g-b(1); f2=b(1)-b(2); f4=b(2)-b(4); f8=b(4)-b(8); m=U&(g>0); s=lambda a:a[m].std(); return s(f1)/s(f4),s(f2)/s(f4),s(f4)/g[m].mean()
if __name__=='__main__':
    T={}
    for f in sorted(glob.glob('s4/*Ns_00.npz')):
        k=os.path.basename(f)[:-7]
        try: u=usable(k)
        except Exception as e: print('skip',k,repr(e)[:60]); continue
        L=[]
        for i in range(len(u)):
            fn=f's4/{k}_{i:02d}.npz'
            if not os.path.exists(fn): continue
            g=np.load(fn)['g']; U=np.kron(u[i],np.ones((8,8),bool))[:g.shape[0],:g.shape[1]]
            if U.sum()>200000: L.append(feat(g[:U.shape[0],:U.shape[1]],U))
        if L: T[k]=np.median(L,0); print(k,len(L),'sheets  finest/coarse %.3f  fine/coarse %.3f  contrast %.3f'%tuple(T[k]),flush=True)
    np.save('faint/sharp.npy',T,allow_pickle=True)
    import sweep as W
    for KEY in('0841_0N','1447_0N'):
        k=KEY+'s'; W.q=8; W.Mp=np.load(f'st/{k}_sh.npy'); W.S=np.load(f'st/{KEY}.npy',mmap_mode='r'); W.mk=np.load(f'st/{k}_mask.npy'); W.D,W.H,W.W=W.S.shape; W.h,W.w=W.mk.shape; W.hc,W.wc=W.h*8,W.w*8; u=usable(k); i=int(np.argmax(u.mean((1,2)))); v=W.layers(i,half=10).astype('f4'); U=np.kron(u[i],np.ones((8,8),bool)); sd=np.std((v[10]-gaussian_filter(v[10],12))[v[10]>0]); r=np.random.default_rng(1)
        c=[('as is',v)]+[(f'blur {s}',gaussian_filter(v,s)) for s in(1,1.5,2,3)]+[(f'noise {s}',v+r.normal(0,s*sd,v.shape)) for s in(.5,1,2)]
        for n,x in c: print(KEY,'sheet',i,n,'%.3f %.3f %.3f'%feat(x[8:13].mean(0),U),flush=True)
