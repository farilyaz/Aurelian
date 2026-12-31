# join sheets of a spot with those of the spots above and below, by position in the scan only (ink never used)
import numpy as np,glob,os,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
def P(k):
    Sh=np.load(f'st/{k}_sh.npy'); F=np.load(f'st/{k}_F.npy'); N=np.load(f'st/{k}_N.npy'); D=np.load(f'st/{k}_map.npy',mmap_mode='r').shape[0]; n,h,w=Sh.shape; C=np.meshgrid((np.arange(h)*8+3.5)/20,(np.arange(w)*8+3.5)/20,indexing='ij'); g=lambda A:np.stack([map_coordinates(A[...,i],C,order=1,mode='nearest') for i in range(3)],-1); m=g(N); m/=np.linalg.norm(m,axis=-1,keepdims=True); return g(F)[None]-(Sh-D//2)[...,None]*m[None],m
def on(k):
    S=np.load(f'st/{k}_sh.npy'); sv=np.load(f'st/{k[:-1]}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]; return np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk
J={}
for sp in('0191_1','0175A_0','1545_2','0125_1'):
    s,i=sp.split('_'); A=sp+'Ns'; PA,mA=P(A); oA=on(A); J[sp]={}
    for b in(0,1):
        B=f'T{s}x{i}_{b}Ns'
        if not os.path.exists(f'st/{B}_sh.npy') or not glob.glob(f's4/{B}_*.npz'): print(sp,b,'neighbour missing'); continue
        PB,_=P(B); oB=on(B); n,h,w=PB.shape[:3]
        for a in range(len(PA)):
            ia=np.flatnonzero(oA[a]); t=cKDTree(PA[a].reshape(-1,3)[ia]); R=[]
            for q in range(n):
                ib=np.flatnonzero(oB[q]); d,j=t.query(PB[q].reshape(-1,3)[ib],distance_upper_bound=40); ok=np.isfinite(d)
                if ok.sum()<300: continue
                V=PB[q].reshape(-1,3)[ib[ok]]-PA[a].reshape(-1,3)[ia[j[ok]]]; nn=mA.reshape(-1,3)[ia[j[ok]]]; nd=np.abs((V*nn).sum(-1)); lat=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); u=lat<8
                if u.sum()<300: continue
                ya,xa=np.divmod(ia[j[ok]][u],w); yb,xb=np.divmod(ib[ok][u],w); R.append((float(np.median(nd[u])),float((nd[u]<3).mean()),q,int(u.sum()),int(np.median(ya-yb)),int(np.median(xa-xb))))
            R.sort()
            if R:
                r=R[0]; run=R[1][0] if len(R)>1 else 99; good=r[0]<3 and r[1]>=.6 and run>=6; print(sp,'sheet',a,'side',b,'best',r[2],'median %.1f share<3 %.2f cells %d shift %s runner-up %.1f'%(r[0],r[1],r[3],r[4:],run),'JOIN' if good else '')
                if good: J[sp][f'{a}_{b}']=[B,r[2],r[4],r[5]]
json.dump(J,open('s4/joins.json','w'))
