import sys,numpy as np
from scipy.stats import rankdata
def auc(a,y): R=rankdata(a); n=y.sum(); return (R[y].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 50<n<len(y)-50 else float('nan')
for nm in (sys.argv[1:] if __name__=="__main__" else []):
    d=np.load(f'gi/P_{nm}.npz'); S=d['S']; H,W=S.shape; p=lambda a:a[:H*20,:W*20].reshape(H,20,W,20).astype('f4').mean((1,3)); f,r,u=p(d['f']),p(d['r']),p(d['pub']); k=np.isfinite(S)
    for n,g in(('all compared',k),('same sheet',k&(abs(S)<3)),('off sheet',k&(abs(S)>8))):
        y=u[g]>110; print(nm,n,g.sum(),'published ink %.3f | AUC forward %.3f reversed %.3f | corr %.3f'%(y.mean(),auc(f[g],y),auc(r[g],y),np.corrcoef(f[g],u[g])[0,1]))
