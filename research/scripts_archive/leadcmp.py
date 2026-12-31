# put every re-reading of a lead on the first piece's frame: leadcmp.py NAME rowtop rowbottom(cells) x0 x1 y0 y1(cells, crop) -> gi/lead_NAME.png
import sys,os,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
n=sys.argv[1]; t0,t1,cx0,cx1,cy0,cy1=map(int,sys.argv[2:8]); d0=np.load(f'gi/P_{n}.npz'); b0=np.load(f'bg/{n}.npz'); X0=b0['X'].astype(float); s0=b0['st']>0
sm=lambda f:np.asarray(Image.fromarray(f).resize((f.shape[1]//5,f.shape[0]//5),Image.BOX))
def frame(d,k='f'): A=sm(d[k]); F=np.zeros((640,760),'u1'); y,x=d['a'][0]*4,d['b'][0]*4; A=A[:640-y,:760-x]; F[y:y+A.shape[0],x:x+A.shape[1]]=A; return F
inm=np.kron(s0,np.ones((4,4)))>0; full=frame(d0); outs=[('first',full),('first, other side',frame(d0,'r'))]; raw=[]
def cor(a,m): return round(float(np.corrcoef(a[m],full[m])[0,1]),3) if m.sum()>50 else None
for L in 'ABCDE':
    if not os.path.exists(f'gi/P_{n}{L}.npz'): continue
    F=frame(np.load(f'gi/P_{n}{L}.npz')); b=np.load(f'bg/{n}{L}.npz'); s=b['st']>0; X=np.where(s[...,None],b['X'].astype(float),np.nan); c=np.argwhere(s); D,i=cKDTree(X[s]).query(X0[s0]); O=np.zeros_like(full); gu,gv=np.gradient(X,axis=1),np.gradient(X,axis=0); q0=X0[s0]
    for j,(r,q) in enumerate(np.argwhere(s0)):
        if D[j]>14: continue
        p=tuple(c[i[j]]); e=q0[j]-X[p]; u,v=gu[p],gv[p]; g=np.isfinite(u).all() and np.isfinite(v).all(); fu,fv=(e@u/(u@u),e@v/(v@v)) if g else (0,0)
        for a in range(4):
            for z in range(4): O[r*4+a,q*4+z]=F[int(np.clip(round((p[0]+fv)*4)+a,0,639)),int(np.clip(round((p[1]+fu)*4)+z,0,759))]
    m=(O>0)&inm; w=m.copy(); w[:t0*4]=0; w[t1*4:]=0; al=inm.copy(); al[:t0*4]=0; al[t1*4:]=0; print(L,'shared cells',m.sum()//16,'of',s0.sum(),'match',cor(O,m),'| in row',w.sum()//16,'of',al.sum()//16,'match',cor(O,w)); outs.append((L+' placed on first',O)); raw.append((L+' own frame',F))
for L in ('m2','p2'):
    if os.path.exists(f'gi/P_{n}{L}.npz'): F=frame(np.load(f'gi/P_{n}{L}.npz')); w=inm.copy(); w[:t0*4]=0; w[t1*4:]=0; print(L,'match in row',cor(F,w)); outs.append((L,F))
C=[]
for t,a in outs+raw:
    if 'own' in t: y,x=np.nonzero(a); a=a[y.min():y.max(),x.min():x.max()]
    else: a=a[cy0*4:cy1*4,cx0*4:cx1*4]
    im=Image.fromarray(a); T=Image.new('L',(480,520),90); s=min(480/im.width,500/im.height); T.paste(im.resize((int(im.width*s),int(im.height*s))),(0,16)); ImageDraw.Draw(T).text((2,2),t,fill=255); C.append(np.asarray(T))
while len(C)%4: C.append(np.zeros_like(C[0]))
Image.fromarray(np.vstack([np.hstack(C[i:i+4]) for i in range(0,len(C),4)])).save(f'gi/lead_{n}.png')
