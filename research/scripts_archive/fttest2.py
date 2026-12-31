# original vs retrained on identical weakened volumes of a scroll neither trained here: fttest.py KEY
import sys; TK=sys.argv[1]; CK=sys.argv[2]; sys.argv=['x','1447_0N']; src=open('faint.py').read().split('out={}')[0]; exec(src)
if TK!='1447_0N':
    vv=np.load(f'ft2/{TK}_v.npy',mmap_mode='r'); T=np.load(f'ft2/{TK}_pub.npy')[None]; h,w=T.shape[1:]; best=np.zeros_like(T); CLEAN=np.percentile(T[0][np.asarray(vv[10,4::8,4::8])[:h,:w]>0],10)+10; W.layers=lambda i,half=10: np.array(vv[:,:h*8,:w*8]); k=TK
# original against retrained
with contextlib.redirect_stdout(io.StringIO()): m2=load(R+'dl_argus3/argus-v3.pth')
m2.load_state_dict(torch.load(CK,map_location='mps',weights_only=True)); m2.eval()
rd=lambda v,md:(lambda r:(torch.mps.empty_cache(),r)[1])(infer(md,np.clip(v,0,255).astype('u1'),start=2,**K)); P_,Y_,Sm={}, {}, {}
for i in range(len(T)):
    t=T[i]; on=best[i]<3; ink=np.nan_to_num(t)>110
    if (on&ink).sum()<400: continue
    v=W.layers(i,half=10).astype('f4'); pap=pool(v[10])>0; M=binary_dilation(ink&on,iterations=2)&pap; free=on&pap&(np.nan_to_num(t,nan=255)<CLEAN)&~binary_dilation(ink,iterations=2); sh,drop=shifts(M,free); neg=free&~binary_dilation(M,iterations=2); pos=ink&on&pap&~binary_dilation(drop,iterations=1)
    if pos.sum()<300 or neg.sum()<1500: continue
    sel=pos|neg; d,a=donor(v,sh); MS=np.zeros((h,w),bool)
    for yy,xx,dy,dx in sh: MS[yy+dy,xx+dx]=True
    s2,dr2=shifts(MS,free&~MS); MS&=~dr2; d2,a2=donor(v,s2); r={}
    for nm,md in(('old',m),('new',m2)):
        for s in(1.,.8,.6,.4,.2,0.): r[f'{nm}_{int(s*100)}']=rd(v if s==1 else blend(v,d,a,s),md)
        r[f'{nm}_back']=rd(v[::-1],md)
        for s in(.6,0.): f=rd(blend(v,d2,a2,s),md); Sm.setdefault(f'{nm}_{int(s*100)}',[]).append(((pool(r[nm+'_100'])[MS]>.6).mean(),(pool(f)[MS]>.6).mean()))
    for n,f in r.items(): P_.setdefault(n,[]).append(pool(f)[sel]); Y_.setdefault(n,[]).append(pos[sel])
    np.savez_compressed(f'ft2/test_{k}_{i:02d}.npz',pos=pos,neg=neg,**{n:(np.clip(f,0,1)*255).astype('u1') for n,f in r.items()}); print('sheet',i,'done',flush=True)
for n in P_: a_,y_=np.concatenate(P_[n]),np.concatenate(Y_[n]); c=np.quantile(a_[~y_],.98); print(k,n,'AUC %.3f  ink at 2%% false alarms %.2f  bright on ink %.2f  off ink %.4f'%(auc(a_,y_),(a_[y_]>c).mean(),(a_[y_]>.6).mean(),(a_[~y_]>.6).mean()),flush=True)
print('sham before/after',{n:np.round(np.mean(x,0),3).tolist() for n,x in Sm.items()})
