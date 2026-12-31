import numpy as np,itertools
from scipy.stats import rankdata
from scipy.ndimage import map_coordinates,gaussian_filter
A=['ink9um','reader-v3','argus-v3','reader-v4']; res={}
def auc(s,y): r=rankdata(s); p=y.sum(); return (r[y].sum()-p*(p+1)/2)/(p*(len(y)-p))
def ap(s,y): o=np.argsort(-s,kind='stable'); y=y[o]; c=np.cumsum(y); return (c/np.arange(1,len(y)+1))[y].mean()
def bg(s,y): t=np.quantile(s[y],.2); return (s[~y]>t).mean()
E={}
for n in range(3):
    d=np.load(f'h841/{n}.npz'); L,S=d['inklabels']>0,d['supervision']>0; h,w=L.shape; yx=np.argwhere(S); yx=yx[::3]; y=L[yx[:,0],yx[:,1]]; X={}
    for m in A:
        a=d[m].astype('f4'); c=[(yx[:,0]+.5)*a.shape[0]/h-.5,(yx[:,1]+.5)*a.shape[1]/w-.5]; X[m]=map_coordinates(a,c,order=1,mode='nearest'); X[m+'~']=map_coordinates(gaussian_filter(a,2),c,order=1,mode='nearest')
    R={m:rankdata(X[m])/len(y) for m in X}; blk=(yx[:,0]//200)*1000+yx[:,1]//200; print(f'sheet {n}: {len(y)} px, ink {y.mean():.3f}, blocks {len(np.unique(blk))}, ink outside supervision {(L&~S).sum()/L.sum():.3f}')
    C={m:R[m] for m in X}
    for k in (2,3,4):
        for c in itertools.combinations(A,k): C['+'.join(c)]=sum(R[m] for m in c); C['+'.join(c)+' ~']=sum(R[m+'~'] for m in c)
    for m,s in C.items(): E.setdefault(m,[]).append((auc(s,y),ap(s,y),bg(s,y)))
    E.setdefault('_boot',[]).append((C,y,blk))
B=E.pop('_boot')
for m,v in sorted(E.items(),key=lambda t:-np.mean([a[0] for a in t[1]])): print(f'{m:44s} AUC',' '.join(f'{a[0]:.3f}' for a in v),f'| mean {np.mean([a[0] for a in v]):.3f} AP {np.mean([a[1] for a in v]):.3f} false marks at 80% found {np.mean([a[2] for a in v]):.3f}')
g=np.random.default_rng(0); best=max(A,key=lambda m:np.mean([a[0] for a in E[m]])); alln='+'.join(A); D=[]
for _ in range(200):
    t=[]
    for C,y,b in B:
        u,inv=np.unique(b,return_inverse=True); idx=[np.flatnonzero(inv==i) for i in range(len(u))] if _==0 else None
        w=np.bincount(g.integers(0,len(u),len(u)),minlength=len(u))[inv]; 
        def wa(s): o=np.argsort(s); yy=y[o]; ww=w[o]; neg=np.cumsum(ww*~yy); return (ww*yy*neg).sum()/((ww*yy).sum()*(ww*~yy).sum())
        t.append(wa(C[alln])-wa(C[best]))
    D.append(np.mean(t))
print('all four minus best single',best,': gain',round(np.mean(D),4),'95% range',np.round(np.percentile(D,[2.5,97.5]),4))
