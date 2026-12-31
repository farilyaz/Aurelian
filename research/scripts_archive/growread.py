# ink on grown sheets against the published map of the trace they should follow: growread.py OUT TRACE.npy INKMAP
import sys,numpy as np
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.stats import rankdata
out,tf,ik=sys.argv[1:4]; z=np.load(f'gi/{out}.npz'); X=z['X'].astype(float); T=np.load(tf); I=np.asarray(Image.open(ik).convert('L')).astype('f4'); y,x=np.meshgrid(np.linspace(0,T.shape[0]-1,T.shape[0]*3),np.linspace(0,T.shape[1]-1,T.shape[1]*3),indexing='ij'); P=np.stack([map_coordinates(T[...,q],[y,x],order=1) for q in range(3)],-1); o=np.isfinite(P).all(-1); ink=map_coordinates(I,[(y[o]+.5)*I.shape[0]/T.shape[0]-.5,(x[o]+.5)*I.shape[1]/T.shape[1]-.5],order=1,mode='nearest'); P=P[o]
m=np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; s=np.isfinite(m).all(-1)&np.isfinite(X).all(-1); d,j=cKDTree(P).query(X[s],distance_upper_bound=30); q=np.isfinite(d); V=np.full((len(d),3),np.nan); V[q]=X[s][q]-P[j[q]]; nd=np.abs((V*m[s]).sum(-1)); lat=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); k=q&(lat<10); t=np.full(len(d),np.nan); t[k]=ink[j[k]]; H,W=X.shape[:2]; pool=lambda a:a[:H*20,:W*20].reshape(H,20,W,20).mean((1,3)); f,r=[pool(z[c].astype('f4'))[s] for c in 'fr']
def auc(a,y): R=rankdata(a); n=y.sum(); return (R[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
new=~z['start'][s]
for nm,g in(('all new cells the trace covers, right or wrong sheet',k&new),('new cells on the same sheet',k&new&(nd<3)),('start cells',k&~new)):
    y=t[g]>110; print(out,nm,g.sum(),'known ink %.3f'%y.mean(),'AUC forward %.3f reversed %.3f'%(auc(f[g],y),auc(r[g],y)) if 50<y.sum()<len(y)-50 else 'too little ink')
Q=np.full((H,W),0,'u1'); tt=np.zeros((H,W)); tt[s]=np.nan_to_num(t); Q=Image.fromarray(tt.astype('u1')).resize((W*5,H*5)); im=np.hstack([np.asarray(Image.fromarray(z[c]).resize((W*5,H*5))) for c in 'fr']+[np.asarray(Q)]); Image.fromarray(im).save(f'gi/{out}.png'); print(im.shape)
