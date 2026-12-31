# error maps of grown patches, and how trimming narrow necks changes them (exploratory)
import json,glob,os,numpy as np
from scipy.ndimage import map_coordinates,binary_opening,label,distance_transform_edt
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
def load(i):
    tf,r,c,s,vid=json.load(open('gr/trtests.json'))[i]; z=np.load(f'gr/tr{i:02d}_00.npz'); X,st,s0,good=z['X'].astype(float),z['st'],z['start'],z['good']; T=np.load(tf); y,x=np.meshgrid(np.linspace(0,T.shape[0]-1,T.shape[0]*3),np.linspace(0,T.shape[1]-1,T.shape[1]*3),indexing='ij'); T=np.stack([map_coordinates(T[...,q],[y,x],order=1) for q in range(3)],-1); T=T[np.isfinite(T).all(-1)]
    m=np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; sel=(st==1)&np.isfinite(m).all(-1); d,j=cKDTree(T).query(X[sel],distance_upper_bound=60); q=np.isfinite(d); V=np.full((len(d),3),np.nan); V[q]=X[sel][q]-T[j[q]]; nd=(V*m[sel]).sum(-1); l=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); nd[~(l<10)]=np.nan; E=np.full(st.shape,np.nan); E[sel]=nd; return s,X,st,s0,good,E
if __name__=='__main__':
    R=[]
    for i in range(10):
        if not os.path.exists(f'gr/tr{i:02d}_00.npz'): continue
        s,X,st,s0,good,E=load(i); a=np.abs(E); im=np.zeros(st.shape+(3,),'u1'); im[st==1]=(45,45,60); im[good&(st==1)]=(95,95,125); im[st==2]=(120,120,0); im[good&(a<3)]=(40,170,60); im[good&(a>=3)&(a<8)]=(230,140,0); im[good&(a>=8)]=(220,40,40); e=s0&~(np.roll(s0,1,0)&np.roll(s0,-1,0)&np.roll(s0,1,1)&np.roll(s0,-1,1)); im[e]=(255,255,255); I=Image.fromarray(im).resize((660,528),0); ImageDraw.Draw(I).text((4,4),f'{i} {s}',fill=(255,255,0)); R.append(np.asarray(I)); L=[]
        for r in(0,3,5,8,12):
            f=st>0; core=good if r==0 else distance_transform_edt(np.pad(good,1))[1:-1,1:-1]>r; lb,n=label(core); keep=np.zeros_like(good)
            ids=np.unique(lb[s0&core]); ids=ids[ids>0]
            if len(ids): b=max(ids,key=lambda t:(lb==t).sum()); keep=lb==b; keep=(distance_transform_edt(~keep)<=r)&good if r else keep
            q=keep&(st==1)&~s0&np.isfinite(E); L.append(f'neck {r}: {(keep&(st==1)).sum()*3.5e-4:.1f}cm2 {np.mean(a[q]<3) if q.sum() else np.nan:.3f}')
        print(i,s,' | '.join(L))
    while len(R)%3: R.append(np.zeros_like(R[0]))
    Image.fromarray(np.vstack([np.hstack(R[j:j+3]) for j in range(0,len(R),3)])).save('gr/trdiag.png')
