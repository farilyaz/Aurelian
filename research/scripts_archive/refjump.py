# do the reference traces themselves leave papyrus / jump between neighbouring cells? and: where the walk first goes off-sheet, whose step breaks?
import json,numpy as np
from bundle import volume
from front import path
from scoregrid import *
def steps(X,V,box):
    a,b,c,d=box; W=X[a:b,c:d]; m=norms(W); out={}
    for ax in(0,1):
        s1=[slice(None)]*2; s2=[slice(None)]*2; s1[ax]=slice(None,-1); s2[ax]=slice(1,None); s1,s2=tuple(s1),tuple(s2); A,B,N=W[s1],W[s2],m[s1]; k=np.isfinite(A).all(-1)&np.isfinite(B).all(-1)&np.isfinite(N).all(-1); e=np.full(k.shape,np.nan); e[k]=path(V,A[k],B[k],N[k]); out[ax]=e
    return out
if __name__=='__main__':
    for LST,pre,ids in(('gr/fresh.json','f',(0,1,2,3,4,6)),('gr/trtests.json','e',(1,4,5,9))):
        L=json.load(open(LST))
        for i in ids:
            tf,r,c,s,v=L[i][:5]; X=np.load(tf).astype(float); V=volume(s,v); z=np.load(f'bg/{pre}{i}.npz'); G,st=z['X'].astype(float),z['st']; S,I=score(G,st,X,r+31,c+36); a=np.abs(S); m=norms(G); rs=[];ms=[];ro=[];mo=[]
            # pairs of neighbouring cells where the offset switches from on-sheet to off by a sheet
            Rm=norms(X)
            for ax in(0,1):
                s1=[slice(None)]*2; s2=[slice(None)]*2; s1[ax]=slice(None,-1); s2[ax]=slice(1,None); s1,s2=tuple(s1),tuple(s2); q=np.isfinite(S[s1])&np.isfinite(S[s2]); sw=q&((np.abs(S[s1]-S[s2])>7)); ok=q&(a[s1]<3)&(a[s2]<3)
                rng=np.random.default_rng(0)
                for w,ra,ma in((sw,rs,ms),(ok,ro,mo)):
                    y,x=np.nonzero(w); 
                    if len(y)>400: j=rng.choice(len(y),400,replace=False); y,x=y[j],x[j]
                    if not len(y): continue
                    A,B,N=G[s1][y,x],G[s2][y,x],m[s1][y,x]; g=np.isfinite(N).all(-1); ma+=list(path(V,A[g],B[g],N[g])>=.85)
                    RA,RB=A-S[s1][y,x][:,None]*N,B-S[s2][y,x][:,None]*m[s2][y,x]; g&=np.isfinite(RB).all(-1); L_=np.linalg.norm(RB-RA,axis=1); ra+=list((path(V,RA[g],RB[g],N[g])>=.85)&(L_[g]<45))
            h=X[max(r-60,0):r+122,max(c-60,0):c+132]; e=steps(X,V,(max(r-60,0),r+122,max(c-60,0),c+132)); al=np.concatenate([e[0][np.isfinite(e[0])],e[1][np.isfinite(e[1])]])
            print(pre,i,s,'reference steps on papyrus %.3f | at ordinary places mine %.2f ref %.2f | at sheet switches (n %d) mine %.2f ref %.2f'%((al>=.85).mean(),np.mean(mo),np.mean(ro),len(ms),np.mean(ms),np.mean(rs)),flush=True)
