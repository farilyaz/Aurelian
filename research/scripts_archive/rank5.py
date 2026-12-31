# true side vs wrong side, only on properly traced papyrus. bootstrap over sheets. known-text 0841 = yardstick
import json,glob,numpy as np
from scipy.ndimage import map_coordinates
O=json.load(open('orient.json')); O['0841']='f'; R=[]; rg=np.random.default_rng(0)
for k0,side in O.items():
    if k0[0]=='_': continue
    k=k0+'_0Ns'; S=np.load(f'st/{k}_sh.npy'); sv=np.load(f'st/{k[:-1]}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]
    u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk; g=np.diff(S,axis=0)>=6; u[1:]&=g; u[:-1]&=g; T=[];W=[];N=[]
    for i in range(len(S)):
        z=np.load(f's4/{k}_{i:02d}.npz'); a,b=z['f'][4::8,4::8],z['r'][4::8,4::8]; m=u[i][:a.shape[0],:a.shape[1]]&(a>0); a,b=(b,a) if side=='r' else (a,b); T.append((a[m]>153).sum()); W.append((b[m]>153).sum()); N.append(m.sum())
    T,W,N=map(np.array,(T,W,N)); ix=rg.integers(0,len(T),(2000,len(T))); e=5; q=(T[ix].sum(1)+e)/(W[ix].sum(1)+e); R.append(((T.sum()+e)/(W.sum()+e),k0,side,T.sum()/N.sum(),W.sum()/N.sum(),*np.percentile(q,[5,95])))
print('scroll side | bright share true side, wrong side | ratio (90% range over sheets)')
for r in sorted(R,reverse=True): print(f'{r[1]:6s} {r[2]} | {r[3]:.3f} {r[4]:.3f} | {r[0]:.2f} ({r[5]:.2f}-{r[6]:.2f})')
