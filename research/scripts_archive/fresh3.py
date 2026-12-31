# final figures of the known-text test (conditions in LOG.md)
import os,numpy as np
from inkscore import auc
R=[]
for i in range(12):
    fn=f'gi/P_h{i}.npz'
    if not os.path.exists(fn): print(i,'NO PIECE -> failed'); R.append((0,0,0,0,1)); continue
    d=np.load(fn); S=d['S']; H,W=S.shape; p=lambda a:a[:H*20,:W*20].reshape(H,20,W,20).astype('f4').mean((1,3)); f,r,u=p(d['f']),p(d['r']),p(d['pub']); k=np.isfinite(S); y=u[k]>110; sh=y.mean(); inf=.05<=sh<=.95; st=np.load(f'bg/h{i}.npz')['st']; ar=(st>0).sum()*(20*9.362e-4)**2; a,b=auc(f[k],y),auc(r[k],y); R.append((a,b,ar,sh,inf)); print(i,'area %.2f cm2 compared %.2f published ink %.2f %s | AUC forward %.3f reversed %.3f | same sheet %.2f'%(ar,k.sum()/(st>0).sum(),sh,'' if inf else '(too little/much ink: not counted)',a,b,(abs(S[k])<3).mean()))
Q=np.array([x[:4] for x in R if x[4]]); m=np.median(Q[:,0]); g=np.median(Q[:,0]-Q[:,1]); s=(Q[:,0]>=.75).mean(); A=np.median([x[2] for x in R]); print('counted',len(Q),'median forward %.3f (>=.80) | median gap %.3f (>=.20) | share >=.75: %.2f (>=.75) | median area %.2f (>=1.0)'%(m,g,s,A),'->','PASS' if len(Q)>=6 and m>=.8 and g>=.2 and s>=.75 and A>=1 else 'FAIL')
