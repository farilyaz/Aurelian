# centre a new spot on the sheet-4 strokes of 1545_1Ns -> seeds_F4.json
import json,numpy as np
from scipy.ndimage import map_coordinates
k='1545_1Ns'; Sh=np.load(f'st/{k}_sh.npy'); F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); D=np.load(f'st/{k}_map.npy',mmap_mode='r').shape[0]; r,c=140,97; C=[[(r*8+3.5)/20],[(c*8+3.5)/20]]
g=lambda A:np.array([map_coordinates(A[...,i],C,order=1)[0] for i in range(3)]); m=g(N); m/=np.linalg.norm(m); p=g(F)-(Sh[4,r,c]-D//2)*m; J=json.load(open('seeds_PHerc1545.json')); s=dict(J['seeds'][1]); print('old centre',s['c'],'new',p); s['c']=p.tolist(); json.dump(dict(path=J['path'],seeds=[s]),open('seeds_PHercF4.json','w'))
