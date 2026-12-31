# lay several overlapping growths on one flat frame by a rigid fit of shared cells: mosaic.py OUT BASE N1 N2 ... (reads bg/ and gi/P_), keeps every reading, mean where they overlap; both sides
import sys,numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
out,names=sys.argv[1],sys.argv[2:]; q=5
def rd(n):
    b=np.load(f'bg/{n}.npz'); d=np.load(f'gi/P_{n}.npz'); s=b['st']>0; return b['X'].astype(float),s,d
def fr(d,k): f=d[k]; A=np.asarray(Image.fromarray(f).resize((f.shape[1]*q//20,f.shape[0]*q//20),Image.BOX)).astype('f4'); F=np.full((160*q,190*q),np.nan,'f4'); y,x=d['a'][0]*q,d['b'][0]*q; A=A[:160*q-y,:190*q-x]; F[y:y+A.shape[0],x:x+A.shape[1]]=A; return F
P={}; X,s,d=rd(names[0]); P[names[0]]=(np.eye(2),np.zeros(2)); todo=list(names[1:]); D={n:rd(n) for n in names}
while todo:
    best=None
    for n in todo:
        for m in P:
            A,sa,_=D[n]; B,sb,_=D[m]; ca,cb=np.argwhere(sa),np.argwhere(sb); e,i=cKDTree(B[sb]).query(A[sa]); k=e<12
            if best is None or k.sum()>best[0]: best=(k.sum(),n,m,ca[k].astype(float),cb[i[k]].astype(float))
    c,n,m,u,v=best; R,t=P[m]; v=v@R.T+t; uc,vc=u.mean(0),v.mean(0); U,S,Vt=np.linalg.svd((u-uc).T@(v-vc)); G=np.diag([1,np.linalg.det(Vt.T@U.T)]); Q=Vt.T@G@U.T; T=vc-Q@uc; r=np.linalg.norm(u@Q.T+T-v,axis=1); print(n,'onto',m,'shared',c,'left over cells median %.2f, 90%% %.2f'%(np.median(r),np.percentile(r,90)),'turn %.1f'%np.degrees(np.arctan2(Q[1,0],Q[0,0]))); P[n]=(Q,T); todo.remove(n)
cs=np.vstack([np.argwhere(D[n][1])@P[n][0].T+P[n][1] for n in names]); lo=np.floor(cs.min(0))-2; hi=np.ceil(cs.max(0))+2; Z=((hi-lo)*q).astype(int); g=np.stack(np.meshgrid(*[np.arange(z) for z in Z],indexing='ij'),-1)/q+lo; R=[]
for k in 'fr':
    a=np.zeros(Z);w=np.zeros(Z)
    for n in names:
        Q,T=P[n]; l=(g-T)@Q; F=fr(D[n][2],k); ok=np.kron(D[n][1],np.ones((q,q))); y=map_coordinates(np.nan_to_num(F),[l[...,0]*q,l[...,1]*q],order=1); z=map_coordinates(ok,[l[...,0]*q,l[...,1]*q],order=0)>0; a+=np.where(z,y,0); w+=z
    R.append(np.where(w>0,a/np.maximum(w,1),0))
np.savez_compressed(f'gi/M_{out}.npz',f=R[0].astype('u1'),r=R[1].astype('u1'),lo=lo); print('area cells',(w>0).sum()//q**2,'size',Z/q); Image.fromarray(np.vstack([R[0],np.full((8,Z[1]),255),R[1]]).astype('u1')).save(f'gi/M_{out}.png')
