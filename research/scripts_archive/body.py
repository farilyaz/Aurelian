import numpy as np
from trim import trim
from scipy.ndimage import distance_transform_edt,binary_closing
R_=[('e',i) for i in(1,4,9)]+[('f',i) for i in(0,1,2,3,4)]; T={}
for p,i in R_:
    st=np.load(f'bg/{p}{i}.npz')['st']; a=np.abs(np.load(f'bg/{p}{i}_sd.npy')); k=np.isfinite(a); row=f'{p}{i} '
    for R in(0,6,8,10,12,14):
        t=trim(st,R) if R else st>0; q=t&k; row+=' | R%d %.1fcm2 %.3f %.3f'%(R,t.sum()*(20*9.366e-4)**2,(a[q]<3).mean(),(a[q]>8).mean()); T.setdefault(R,[]).append((q.sum(),(a[q]<3).sum(),(a[q]>8).sum(),t.sum()*(20*9.366e-4)**2))
    print(row)
for R,v in T.items(): v=np.array(v,float); print(R,'pooled %.3f off>8 %.3f median area %.2f'%(v[:,1].sum()/v[:,0].sum(),v[:,2].sum()/v[:,0].sum(),np.median(v[:,3])))
# accuracy against order of growth and width
for lo,hi in((0,40),(40,80),(80,120),(120,160),(160,220),(220,400)):
    g=b=n=0
    for p,i in R_:
        z=np.load(f'bg/{p}{i}.npz'); a=np.abs(np.load(f'bg/{p}{i}_sd.npy')); q=np.isfinite(a)&(z['nw']>=lo)&(z['nw']<hi); n+=q.sum(); g+=(a[q]<3).sum(); b+=(a[q]>8).sum()
    print('round',lo,hi,n,'%.3f %.3f'%(g/max(n,1),b/max(n,1)))
