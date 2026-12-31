from up import *
from canon import *
from shard import SVol
from levels import Stack
import glob,tifffile,os,threading,queue
from scipy.ndimage import binary_dilation
M=np.load('reg/M.npy'); A=np.linalg.inv(M[:,:3]); V=SVol('PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/',cap=1100,n=32); BK=2; ST=112; P=256; U=32
K=sys.argv[1]; St=Stack(K); y0c,y1c,x0c,x1c=[int(q)//8 for q in sys.argv[2].split(',')]; m=loadc(); D=-np.arange(-31,31)
levs=[int(x) for x in sys.argv[3:]]
for lev in levs:
    k=f'{K}_c{y0c}_{x0c}_L{lev:03d}s'
    if os.path.exists(f'ol/{k}.npz'): continue
    F=((St.surf(lev)-M[:,3])@A.T)*4+1.5; F=F[y0c:y1c,x0c:x1c]
    N=normals(F); H,W=F.shape[0]*U,F.shape[1]*U; g=np.isfinite(N).all(-1)&np.isfinite(F).all(-1); T=set((i,j) for i in range((H-P)//ST+1) for j in range((W-P)//ST+1) if g[i*ST//U:(i*ST+P)//U+1,j*ST//U:(j*ST+P)//U+1].mean()>.95); B={}
    for i,j in T: B.setdefault((i//BK,j//BK),[]).append((i,j))
    S=sorted(B); S=[s for r in sorted({s[0] for s in S}) for s in sorted([x for x in S if x[0]==r],reverse=r%2==1)]; print(k,'tiles',len(T),'blocks',len(S),flush=True); Q=queue.Queue(1)
    def prod():
        for s in S:
            y0,x0=s[0]*BK*ST,s[1]*BK*ST; n_=(BK-1)*ST+P; y1,x1=min(y0+n_,H),min(x0+n_,W); G=grid(F,y0,y1,x0,x1,U); m_=grid(N,y0,y1,x0,x1,U); ok=np.isfinite(G).all(-1)&np.isfinite(m_).all(-1); R_=np.zeros((62,)+ok.shape,'u1'); o=ok[::8,::8]; V.ensure(sorted(set(map(tuple,(np.concatenate([(G[::8,::8][o]+e*m_[::8,::8][o]).astype(int)//64 for e in(-31,-10,10,31)])).tolist())))) if o.any() else None
            for a in range(0,ok.shape[0],208):
                for b in range(0,ok.shape[1],208):
                    o=ok[a:a+208,b:b+208]
                    if not o.any(): continue
                    q=m_[a:a+208,b:b+208][o]; q/=np.linalg.norm(q,axis=-1,keepdims=True); t=np.zeros((62,)+o.shape,'u1'); t[:,o]=np.clip(np.rint(V.sample(G[a:a+208,b:b+208][o][None]+D[:,None,None]*q[None])),0,255); R_[:,a:a+208,b:b+208]=t
            Q.put((s,R_))
        Q.put(None)
    threading.Thread(target=prod,daemon=True).start(); h,w_=H//4,W//4; O=np.zeros((2,h,w_),'f4'); C=np.zeros((h,w_),'f4'); SF=np.zeros((h,w_),'u1'); w=np.outer(np.hanning(66)[1:-1],np.hanning(66)[1:-1]).astype('f4'); t0=time.time(); nt=nh=bn=0
    while (it:=Q.get()) is not None:
        s,R_=it; y0,x0=s[0]*BK*ST,s[1]*BK*ST; z=R_[25:37].mean(0); a,b=z.shape[0]//4,z.shape[1]//4; z=z[:a*4,:b*4].reshape(a,4,b,4).mean((1,3)); SF[y0//4:y0//4+a,x0//4:x0//4+b]=np.maximum(SF[y0//4:y0//4+a,x0//4:x0//4+b],z.astype('u1'))
        for i,j in sorted(B[s]):
            y,x=i*ST-y0,j*ST-x0; v=np.minimum(R_[:,y:y+P,x:x+P],200)
            if v.shape[1:]!=(P,P) or (v[31]>0).mean()<.5: continue
            f=lambda u:torch.sigmoid(m(torch.from_numpy((u.astype('f4')/200)[None,None]).to('mps').half()).float()).cpu().numpy()[0,0]
            with torch.no_grad():
                pf=f(v); hot=pf.max()>.3; pr=f(np.ascontiguousarray(v[::-1])) if hot else np.zeros_like(pf); p=np.stack([pf,pr]); nh+=hot
            Y,X_=i*ST//4,j*ST//4; O[:,Y:Y+64,X_:X_+64]+=p*w; C[Y:Y+64,X_:X_+64]+=w; nt+=1
        torch.mps.empty_cache(); bn+=1
        if bn%8==0: np.savez_compressed('ol/partd.npz',O=(O/np.maximum(C,1e-6)).astype('f2'),SF=SF)
        (bn%8==0 or nt==len(T)) and print(k,s,nt,'hot',nh,'of',len(T),round(time.time()-t0),'s MB',V.bytes//10**6,flush=True)
    np.savez_compressed('ol/partd.npz',O=(O/np.maximum(C,1e-6)).astype('f2'),SF=SF); os.rename('ol/partd.npz',f'ol/{k}.npz')
