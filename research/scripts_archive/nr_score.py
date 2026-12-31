import numpy as np,json,os
from inkscore import auc
L=json.load(open('nr/list.json')); T=[]
def cells(k,s):
    d=np.load(f'gi/P_{k}.npz'); f=d[s]; H,W=f.shape[0]//20,f.shape[1]//20; q=f[:H*20,:W*20].reshape(H,20,W,20).mean((1,3)); F=np.full((160,190),np.nan); F[d['a'][0]:d['a'][0]+H,d['b'][0]:d['b'][0]+W]=q; return F[45:115,60:130]
for k,w in enumerate(L):
    if not os.path.exists(f'gi/P_z{k}n.npz'): print(k,w,'missing'); continue
    y=np.load(f'nr/z{k}.npy')>110; R={}
    for t in ('','n'):
        for s in 'fr': R[t+s]=cells(f'z{k}{t}',s)
    g=np.all([np.isfinite(v) for v in R.values()],0); a={q:auc(v[g],y[g]) for q,v in R.items()}; s=max('fr',key=lambda s:a[s]+a['n'+s]); o='r' if s=='f' else 'f'; b=auc(R[s][g]+R['n'+s][g],y[g]); T.append([a[s],a['n'+s],b,a[o],a['n'+o]]); print(k,w[0],'side',s,'old %.3f new %.3f both %.3f | wrong side old %.3f new %.3f'%tuple(T[-1]))
T=np.array(T); print('median',np.median(T,0).round(3),'new better in',(T[:,1]>T[:,0]).sum(),'both better in',(T[:,2]>T[:,0]).sum(),'of',len(T))
