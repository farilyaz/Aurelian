import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
k='1545_1Ns'; S=np.load(f'st/{k}_sh.npy'); sv=np.load('st/1545_1N_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]; u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk; g=np.diff(S,axis=0)>=6; u[1:]&=g; u[:-1]&=g; O=np.load('s4/f4test.npz')
def auc(s,y): r=rankdata(s); n=y.sum(); return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
for i in (2,4):
    U=np.kron(u[i],np.ones((8,8),bool))[:O['argus_4_f'].shape[0],:O['argus_4_f'].shape[1]]; a=O[f'argus_{i}_f']; q=lambda x:x[::4,::4][U[::4,::4]]; b=(a>.6); print('sheet',i,'A usable share of bright area',round(U[b].mean(),2),'| B corr -2',round(np.corrcoef(q(a),q(O[f'argus_{i}_m2']))[0,1],2),'+2',round(np.corrcoef(q(a),q(O[f'argus_{i}_p2']))[0,1],2),'| C reader-v4 true',round(auc(q(O[f'rv4_{i}_f']),q(b)),3),'wrong',round(auc(q(O[f'rv4_{i}_r']),q(b)),3),'argus wrong',round(auc(q(O[f'argus_{i}_r']),q(b)),3))
