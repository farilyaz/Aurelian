import sys,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
k=sys.argv[1]; u=np.load(f'st/{k}_fl.npy').astype('f4'); m=np.load(f'st/{k}_mask.npy'); mp=np.load(f'st/{k}_map.npy',mmap_mode='r'); D,h,w=u.shape; ok=m.copy(); ok[:,:w//4]=False
s=gaussian_filter1d(u,1,axis=0); a=s[:,ok]; g=a-gaussian_filter1d(a,10,axis=0); p=g.mean(1); pk,_=find_peaks(p,distance=6,prominence=.4); step=np.diff(pk); print('sheet peaks',pk.tolist()); print('spacing voxels median',np.median(step),'=',round(float(np.median(step))*9.612),'um')
rows=[]
for l in pk:
    H=np.asarray(mp[l]); val=m&(H>14)&(H<D-15); void=(u[max(l-2,0):l+3].mean(0)<70); gap=(u[l+3:l+10].min(0)<60)|(u[max(l-9,0):l-2].min(0)<60); rows.append((int(l),round(val.mean()/m.mean(),2),round(float(void[val].mean()),3) if val.any() else 1,round(float(gap[val].mean()),2) if val.any() else 0))
print('level, inside, void share, touching a gap'); [print(*r) for r in rows]; np.save(f'st/{k}_pk.npy',pk)
