# where are the well-traced flat sheets? local fibre regularity: high share of gradient energy along rows/cols vs diagonals, and few voids
import glob,numpy as np
from scipy.ndimage import uniform_filter,gaussian_filter
for f in sorted(glob.glob('rs/*.npy')):
    v=np.load(f,mmap_mode='r'); g=np.asarray(v[8:13]).mean(0).astype('f4'); ok=g>0; a=gaussian_filter(g,1); y,x=np.gradient(a); J=[uniform_filter(t,160)[::80,::80] for t in(x*x,y*y,x*y)]; m=uniform_filter(ok.astype('f4'),160)[::80,::80]
    c=np.abs(J[0]-J[1]) ; d=2*np.abs(J[2]); reg=1-d/(J[0]+J[1]+1e-6); void=uniform_filter(((g<60)&ok).astype('f4'),160)[::80,::80]
    good=(m>.98)&(reg>.85)&(void<.12); print(f[3:-4],'cm2 good',round(good.sum()*(80*9.612e-4)**2,2),'of',round(ok.sum()*(9.612e-4)**2,1)); np.save('os/good_'+f[3:-4]+'.npy',good)
