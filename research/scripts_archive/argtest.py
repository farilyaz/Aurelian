from inkrun import *
from PIL import Image
from scipy.stats import rankdata
d=np.load('ctl/w047_out.npz'); g=d['g']; v=np.load('ctl/w047.npy'); torch.mps.set_per_process_memory_fraction(.35)
lab=g>np.percentile(g,99)*.5; print('ink share in sharp map',round(float(lab.mean()),3))
def sc(n,x):
    a=x[::4,::4].ravel(); y=lab[::4,::4].ravel(); r=rankdata(a); p=y.sum(); print(f'{n:22s} corr {np.corrcoef(a,g[::4,::4].ravel())[0,1]:.3f}  AUC {(r[y].sum()-p*(p+1)/2)/(p*(len(y)-p)):.3f}',flush=True)
sc('old s43',d['f']); sc('old s43 reversed',d['r'])
m=load(R+'dl_argus/argus-v2.pth'); t=time.time(); K=dict(P=256,stride=128,bs=2)
S={s:infer(m,v,start=s,**K) for s in(3,5,7)}; print('s per pass',round((time.time()-t)/3)); [sc(f'argus start {s}',x) for s,x in S.items()]
f=np.mean(list(S.values()),0); sc('argus mean',f); r=infer(m,v,start=5,rev=True,**K); sc('argus reversed',r); sc('old+argus',f+d['f']); np.savez_compressed('ctl/argus.npz',f=f,r=r)
u=lambda x:(np.clip((x-np.percentile(x,1))/(np.percentile(x,99.5)-np.percentile(x,1)),0,1)*255).astype('u1')
Image.fromarray(np.vstack([np.hstack([u(d['f']),u(f)]),np.hstack([u(g),u(r)])])).resize((1800,1800),Image.LANCZOS).save('ctl/argus.png')
