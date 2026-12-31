import glob,tifffile,numpy as np
M=np.load('reg/M.npy'); A=np.linalg.inv(M[:,:3]); tot=0
for d in sorted(glob.glob('m1203/*')):
    X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); p=X[(X>0).all(-1)]; f=(p-M[:,3])@A.T; k=((f>12)&(f<np.array([3773,6612,6612]))).all(1); a=k.sum()*(20*9.362e-4)**2; tot+=a
    if k.any(): print(d.split('_')[-1],'cm2 in sharp scan',round(a,1),'chunks L2',len(np.unique((f[k]//128).astype(int),axis=0)),'L0',len(np.unique((f[k]*4//128).astype(int),axis=0)),'z',p[:,0].min().round(),p[:,0].max().round())
print('total',round(tot,1))
