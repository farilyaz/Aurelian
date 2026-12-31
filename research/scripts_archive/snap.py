# find sheets in the flattened surface prediction and snap each to its crest: snap.py KEYs  -> st/KEY_sh.npy (n,h,w) depths in stack layers
import sys,numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter,gaussian_filter1d
from scipy.signal import find_peaks
def snap(k,r=5,sig=2.5,verbose=1):
    b=k[:-1]; M=np.load(f'st/{k}_map.npy').astype('f4'); sv=np.load(f'st/{b}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; sv=gaussian_filter(sv,(.8,.5,.5))
    Y,X=np.meshgrid(np.arange(h),np.arange(w),indexing='ij'); u=np.stack([map_coordinates(sv,[M[i],Y,X],order=1) for i in range(D)]); np.save(f'st/{k}_u.npy',u.astype('u1')); p=gaussian_filter1d(u[:,mk].mean(1),1); pk,_=find_peaks(p,distance=5,prominence=4); pk=pk[(pk>10)&(pk<D-11)]; O=[];C=[]
    for q in pk:
        c=np.full((h,w),float(q),'f4')
        for it,(rr,s) in enumerate(((r,sig*2),(3,sig),(2,sig*.6))):
            o=np.arange(-rr,rr+1); v=np.stack([map_coordinates(u,[c+d,Y,X],order=1) for d in o]); wt=v**3; m=wt.sum(0)+1e-3; d=(wt*o[:,None,None]).sum(0)/m; g=np.minimum(v.max(0)/80,1)**2*mk+1e-4; c=c+gaussian_filter(d*g,s)/gaussian_filter(g,s)
        cov=((map_coordinates(u,[c,Y,X],order=1)>60)&mk).sum()/mk.sum(); O.append(map_coordinates(M,[np.clip(c,0,D-1),Y,X],order=1)); C.append(cov)
    O=np.stack(O); np.save(f'st/{k}_sh.npy',O); np.save(f'st/{k}_shc.npy',np.array(C)); np.save(f'st/{k}_shp.npy',pk)
    verbose and print(k,len(pk),'sheets, peaks',pk.tolist(),'coverage',np.round(C,2).tolist(),flush=True)
if __name__=='__main__': [snap(k) for k in sys.argv[1:]]
