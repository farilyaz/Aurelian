import sys,numpy as np; from sweep import *
for l in range(34,204,40):
    v=layers(l); h=v[6:11].mean(0).astype('f4'); g=np.load(f'sa/{k[1:]}_{l:03d}.npz')['g'].astype('f4'); ok=(g>0)&(h>0); print('texture match sharp vs coarse, depth',l,round(float(np.corrcoef(g[ok],h[ok])[0,1]),3),'coverage',round(float((h>0).mean()),2),'shifted control',round(float(np.corrcoef(g[ok],np.roll(h,60,1)[ok])[0,1]),3))
