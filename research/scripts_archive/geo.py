import glob,tifffile,numpy as np
from scipy.spatial import cKDTree
S={}
for d in sorted(glob.glob('m1203/*')):
    X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); ok=(X>0).all(-1); S[d[-6:]+'_'+d.split('_')[-1][:12]]=X
    n=np.linalg.norm(np.diff(X,axis=1),axis=-1)[ok[:,1:]&ok[:,:-1]]; P=X[ok].astype(int)//128
    print(d.split('_')[-1],X.shape[:2],'valid',round(ok.mean(),2),'step',round(float(np.median(n)),1),'chunks touched',len(np.unique(P,axis=0)))
