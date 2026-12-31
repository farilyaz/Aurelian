# one line per spot: how strong and crisp the marks are, forward and reversed. Known-text spots first.
import glob,os,numpy as np
from scipy.ndimage import gaussian_gradient_magnitude
def st(a,ok): a=a[::4,::4].astype('f4')/255; b=a>.6; e=gaussian_gradient_magnitude(a,1)[b&ok]; return b[ok].mean(),(a[ok]>.85).mean()
K=[('s3','0139_2Hs'),('s4','0841_0Ns')]+[('s4',k) for k in sorted({os.path.basename(f)[:-7] for f in glob.glob('s4/*Ns_[0-9][0-9].npz')}) if not k.startswith('0841')]
print('spot        sheets | share >0.6 median fwd back | very bright >0.85 mean fwd back | sheets with fwd bright >3x back and >2%')
for d,k in K:
    R=[]
    for f in sorted(glob.glob(f'{d}/{k}_[0-9][0-9].npz')): x=np.load(f); ok=(x['f'][::4,::4]>0); R.append((*st(x['f'],ok),*st(x['r'],ok)))
    R=np.array(R); print(f'{k:11s} {len(R):3d} | {np.median(R[:,0]):.3f} {np.median(R[:,2]):.3f} | {R[:,1].mean():.4f} {R[:,3].mean():.4f} | {int(((R[:,1]>3*R[:,3])&(R[:,1]>.02)).sum())}')
