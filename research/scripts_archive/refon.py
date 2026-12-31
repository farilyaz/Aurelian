# share of a reference trace patch lying within 2 voxels of predicted papyrus, before any tracing: refon(X,V,y,x,half)
import numpy as np
from front import samp
def refon(X,V,y,x,h=30):
    a,b=max(y-h,0),max(x-h,0); W=X[a:y+h+1,b:x+h+1].astype(float); m=np.cross(np.gradient(W,axis=0),np.gradient(W,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; k=np.isfinite(m).all(-1)&np.isfinite(W).all(-1); k&=np.add.outer(np.arange(k.shape[0]),np.arange(k.shape[1]))%2==0
    if k.sum()<50: return 0.,0.
    P=W[k][:,None]+np.arange(-2,3)[None,:,None]*m[k][:,None]; return float((samp(V,P).max(1)>60).mean()),float(np.isfinite(W).all(-1).mean())
