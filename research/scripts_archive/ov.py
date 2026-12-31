import glob,tifffile,numpy as np
from scipy.spatial import cKDTree
S={}
for d in sorted(glob.glob('m1203/*')):
    X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); S[d.split('_')[-1]]=X[(X>0).all(-1)]
T={k:cKDTree(v) for k,v in S.items()}; keep=[]
for k in sorted(S,key=lambda k:-len(S[k])):
    o=[(round(float((T[j].query(S[k],distance_upper_bound=12)[0]<12).mean()),2),j[-9:]) for j in keep]; m=max(o,default=(0,'')); new=1-float(np.any([T[j].query(S[k],distance_upper_bound=12)[0]<12 for j in keep],0).mean()) if keep else 1
    if new>.4: keep.append(k)
    print(k,len(S[k]),'cm2',round(len(S[k])*(20*9.362e-4)**2,1),'max overlap',m,'new',round(new,2),'KEEP' if k in keep else '')
