# can faint ink be recovered? same weakened ink, several ways of reading it: faint2.py KEY
import sys; KEY=sys.argv[1]
src=open('faint.py').read().split('out={}')[0]; exec(src)
with contextlib.redirect_stdout(io.StringIO()): m4=load(R+'dl_r4/reader-v4.pth')
def rd(v,md,start=2,tta=False): r=infer(md,np.clip(v,0,255).astype('u1'),start=start,tta=tta,**K); torch.mps.empty_cache(); return r
P_,Y_={}, {}
for i in range(len(T)):
    t=T[i]; on=best[i]<3; ink=np.nan_to_num(t)>110
    if (on&ink).sum()<400: continue
    v=W.layers(i,half=10).astype('f4'); pap=pool(v[10])>0; M=binary_dilation(ink&on,iterations=2)&pap; free=on&pap&(np.nan_to_num(t,nan=255)<CLEAN)&~binary_dilation(ink,iterations=2); sh,drop=shifts(M,free); neg=free&~binary_dilation(M,iterations=2); pos=ink&on&pap&~binary_dilation(drop,iterations=1)
    if pos.sum()<300 or neg.sum()<1500: continue
    sel=pos|neg; base=pool(rd(v,m)); 
    if auc(base[sel],pos[sel])<.8: continue
    d,a=donor(v,sh); r={}
    for s in (.6,.4,.2,0.):
        x=blend(v,d,a,s); one=rd(x,m); dep=(one+rd(x,m,0)+rd(x,m,4))/3; tta=rd(x,m,tta=True); r4=rd(x,m4)
        for n,f in dict(one=one,depth=dep,flips=tta,reader4=r4).items(): r[f'{n}_{int(s*100)}']=f
        lg=lambda f:np.log(np.clip(f,1e-4,1-1e-4)/(1-np.clip(f,1e-4,1-1e-4))); r[f'all_{int(s*100)}']=1/(1+np.exp(-(lg(dep)+lg(tta)+lg(r4))/3))
    for n,f in r.items(): P_.setdefault(n,[]).append(pool(f)[sel]); Y_.setdefault(n,[]).append(pos[sel])
    print(k,'sheet',i,' '.join(f'{n}:{auc(pool(f)[sel],pos[sel]):.3f}' for n,f in r.items()),flush=True)
    np.savez_compressed(f'faint/rec_{k}_{i:02d}.npz',pos=pos,neg=neg,**{n:np.round(np.clip(f,0,1)*65535).astype('u2') for n,f in r.items()})
for n in P_: a_,y_=np.concatenate(P_[n]),np.concatenate(Y_[n]); c=np.quantile(a_[~y_],.98); print('POOLED',k,n,'AUC',round(auc(a_,y_),3),'ink found at 2% false alarms',round(float((a_[y_]>c).mean()),2),flush=True)
