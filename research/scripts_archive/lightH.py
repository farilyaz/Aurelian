# trace-free light peel: light.py SAMPLE VOLID i...   (plane at seed -> surface prediction -> flatten), no raw CT download
import sys,json,subprocess,numpy as np
from up import *
from scipy.ndimage import gaussian_filter
s,vid=sys.argv[1:3]; J=json.load(open(f'seeds_{s}H.json')); R=np.load('st/C9_F.npy'); zs=np.sign(np.nanmedian(np.diff(R[...,0],axis=0)))
for i in map(int,sys.argv[3:]):
    if i>=len(J['seeds']): continue
    r=J['seeds'][i]; k=f'{s[5:]}_{i}H'; n,t1,t2=[np.array(r[x]) for x in('n','t1','t2')]; t2=t2*zs*np.sign(t2[0] or 1); c=np.array(r['c']); a,b=np.meshgrid(np.arange(-32,33)*20.,np.arange(-37,38)*20.,indexing='ij'); mk=lambda g:c+a[...,None]*t2+g*b[...,None]*t1; F=mk(1)
    if np.nanmean(normals(F)[5:-5,5:-5]@n)<0: F=mk(-1)
    N=np.broadcast_to(n/np.linalg.norm(n),F.shape).copy(); np.save(f'st/{k}_F.npy',F); np.save(f'st/{k}_N.npy',N); D,h,w=221,162,187; np.save(f'st/{k}_map.npy',np.zeros((D,h,w),'u1')); np.save(f'st/{k}_mask.npy',np.ones((h,w),bool))
    for cmd in (['surfv.py',k,vid,s],['flats.py',k]): subprocess.run([sys.executable]+cmd,check=True,stdout=subprocess.DEVNULL)
    print(k,'score',round(r['score'],3),'ok',flush=True)
