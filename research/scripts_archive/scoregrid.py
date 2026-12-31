# score a grown piece against a reference trace by walking BOTH grids together from the start, so a cell is only ever compared with the matching part of the reference, never with another winding of it.
# off-sheet = distance along the sheet normal to that part of the reference. Cells where the reference has no data at the matching place are "not comparable".
import json,sys,numpy as np
from collections import deque
def norms(G):
    m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); return m/(np.linalg.norm(m,axis=-1,keepdims=True)+1e-9)
def score(G,st,X,y0,x0,R=5,maxhole=12):
    H,W=st.shape; m=norms(G); S=np.full(st.shape,np.nan); I=np.full(st.shape+(2,),np.nan); hole=np.zeros(st.shape,int); k=st>0; ch,cw=X.shape[:2]; fin=np.isfinite(X).all(-1)
    c=(H//2,W//2); 
    if not k[c]: y,x=np.nonzero(k); j=((y-c[0])**2+(x-c[1])**2).argmin(); c=(int(y[j]),int(x[j]))
    seen=np.zeros(st.shape,bool); q=deque([c]); I[c]=(y0+c[0]-H//2,x0+c[1]-W//2); seen[c]=True; J=np.tile(np.eye(2),(H,W,1,1))
    ring=np.stack(np.meshgrid(np.arange(-R,R+1),np.arange(-R,R+1),indexing='ij'),-1).reshape(-1,2)
    while q:
        a,b=q.popleft(); p=I[a,b]; g=G[a,b]; n=m[a,b]
        if not np.isfinite(n).all():
            for r in(1,2):
                w=m[max(a-r,0):a+r+1,max(b-r,0):b+r+1].reshape(-1,3); w=w[np.isfinite(w).all(1)]
                if len(w): n=w.mean(0); n/=np.linalg.norm(n)+1e-9; break
        t=np.round(p).astype(int)+ring; t=t[(t[:,0]>=0)&(t[:,0]<ch-1)&(t[:,1]>=0)&(t[:,1]<cw-1)]; t=t[fin[t[:,0],t[:,1]]] if len(t) else t; ok=False
        if len(t) and np.isfinite(n).all():
            d=X[t[:,0],t[:,1]]-g; s=d@n; lat=np.linalg.norm(d-s[:,None]*n,axis=1); j=lat.argmin()
            u,v=t[j]; 
            if lat[j]<15:
                # refine inside the cell with local tangents
                uu=[min(max(u-1,0),ch-2),min(u+1,ch-1)]; vv=[min(max(v-1,0),cw-2),min(v+1,cw-1)]; A,B=X[uu[1],v]-X[uu[0],v],X[u,vv[1]]-X[u,vv[0]]; du=dv=0.
                if np.isfinite(A).all() and np.isfinite(B).all():
                    M=np.stack([A/2,B/2],1); e=g-X[u,v]; P=np.eye(3)-np.outer(n,n); z=np.linalg.lstsq(P@M,P@e,rcond=None)[0]; z=np.clip(z,-1.5,1.5); du,dv=z; S[a,b]=(g-(X[u,v]+M@z))@n
                else: S[a,b]=-s[j]
                I[a,b]=(u+du,v+dv); ok=True; hole[a,b]=0
        for e,f in((1,0),(-1,0),(0,1),(0,-1)):
            i,l=a+e,b+f
            if 0<=i<H and 0<=l<W and k[i,l] and not seen[i,l] and hole[a,b]<maxhole: seen[i,l]=True; I[i,l]=I[a,b]+(e,f); hole[i,l]=hole[a,b]+1; q.append((i,l))
    return S,I
def run(LST,pre,ids,out=True):
    L=json.load(open(LST)); R=[]
    for i in ids:
        tf,r,c,s,v=L[i][:5]; X=np.load(tf).astype(float); z=np.load(f'bg/{pre}{i}.npz'); st=z['st']; 
        if (st>0).sum()<50: print(pre,i,s,'nothing traced'); R.append((0,0,0,0,0)); continue
        S,I=score(z['X'].astype(float),st,X,r+31,c+36); np.save(f'bg/{pre}{i}_sg.npy',S); a=np.abs(S); k=np.isfinite(a); px={'PHerc1447':8.64e-4}.get(s,9.366e-4); ar=(st>0).sum()*(20*px)**2; R.append((ar,k.sum(),(a[k]<3).mean(),(a[k]>8).mean(),k.sum()/(st>0).sum())); print(pre,i,s,'area %.1f | compared %d (%.2f of cells) same sheet %.3f within 5 %.3f off>8 %.3f'%(ar,k.sum(),R[-1][4],R[-1][2],(a[k]<5).mean(),R[-1][3]),flush=True)
    return R
if __name__=='__main__': run(sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')])
