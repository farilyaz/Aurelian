# re-trace seeds centred on marks and tilted to the local sheet: writes seeds_PHercR<scroll>.json
import json,numpy as np
from scipy.ndimage import map_coordinates
T=json.load(open('tallmap.json'))
for s,i,sh,r,c in(('0483A',3,12,69,119),('0175B',4,3,107,155)):
    k=f'{s}_{i}Ns'; S=np.load(f'st/{k}_sh.npy')[sh]; F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); D=np.load(f'st/{k}_map.npy',mmap_mode='r').shape[0]; mk=np.load(f'st/{k}_mask.npy')
    def pos(r,c):
        C=[(np.atleast_1d(r)*8+3.5)/20,(np.atleast_1d(c)*8+3.5)/20]; g=lambda A:np.stack([map_coordinates(A[...,a],C,order=1,mode='nearest') for a in range(3)],-1); m=g(N); m/=np.linalg.norm(m,axis=-1,keepdims=True); return g(F)-(map_coordinates(S,[np.atleast_1d(r),np.atleast_1d(c)],order=1)-D//2)[:,None]*m,m
    p,m=pos(r,c); p,m=p[0],m[0]; R,Cc=np.mgrid[max(r-25,2):min(r+26,S.shape[0]-2),max(c-25,2):min(c+26,S.shape[1]-2)]; Q,_=pos(R.ravel(),Cc.ravel()); u=np.linalg.svd(Q-Q.mean(0),full_matrices=False)[2][2]; u=u*np.sign(u@m)
    J=json.load(open(f'seeds_PHerc{s}.json')); q=dict(J['seeds'][i]); t1=np.array(q['t1']); t1=t1-(t1@u)*u; t1/=np.linalg.norm(t1); t2=np.cross(u,t1); t2*=np.sign(t2@np.array(q['t2'])) 
    print(s,'shift',np.round(p-np.array(q['c'])),'tilt deg',round(float(np.degrees(np.arccos(np.clip(u@m,-1,1)))),1)); q.update(c=p.tolist(),n=u.tolist(),t1=t1.tolist(),t2=t2.tolist()); json.dump(dict(path=J['path'],seeds=[q]),open(f'seeds_PHercR{s}.json','w')); T[f'PHercR{s}']=f'PHerc{s}'
json.dump(T,open('tallmap.json','w'))
