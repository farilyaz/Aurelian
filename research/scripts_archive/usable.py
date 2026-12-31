# share of each spot that is properly traced: on a surface-prediction crest and >=6 layers from both neighbouring sheets. mean per sheet, and total cm2
import glob,json,re,numpy as np
from scipy.ndimage import map_coordinates
for f in sorted(glob.glob('st/*_?Ns_sh.npy')):
    k=f[3:-7]; S=np.load(f); sv=np.load(f'st/{k[:-1]}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]
    if len(S)<3: continue
    u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk; g=np.diff(S,axis=0)>=6; u[1:]&=g; u[:-1]&=g; um=8.64 if re.match('0175|0483|0490|0800|1218|0268',k) else 9.362
    print(f'{k:10s} sheets {len(S):2d} usable {u.mean():.2f} total {u.sum()*(8*um*1e-4)**2:.1f} cm2')
