import numpy as np,glob
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
W=[]
for f in sorted(glob.glob('w1447/w*.npy')):
    X=np.load(f); y,x=np.meshgrid(np.linspace(0,X.shape[0]-1,X.shape[0]*3),np.linspace(0,X.shape[1]-1,X.shape[1]*3),indexing='ij'); Z=np.stack([map_coordinates(X[...,i],[y,x],order=1) for i in range(3)],-1); W.append((f[-8:-4],Z[np.isfinite(Z).all(-1)]))
R=[]
for i in(7,9,11):
    z=np.load(f'gr/1447_0Ns_{i:02d}.npz'); X,st,s0=z['X'].astype(float),z['st'],z['start']; m=np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; row=[]; sel=(st==1)&np.isfinite(m).all(-1); S={}
    for nm,T in W:
        lo,hi=X[sel].min(0)-30,X[sel].max(0)+30; T=T[((T>lo)&(T<hi)).all(1)]
        if len(T)<500: continue
        d,j=cKDTree(T).query(X[sel],distance_upper_bound=60); ok=np.isfinite(d); V=np.full((len(d),3),np.nan); V[ok]=X[sel][ok]-T[j[ok]]; nd=(V*m[sel]).sum(-1); lat=np.sqrt(np.maximum((V**2).sum(-1)-nd**2,0)); nd[~(lat<10)]=np.nan; S[nm]=nd; a=np.abs(nd); print(i,nm,'covers',int(np.isfinite(a).sum()),'within 3: %.2f'%np.nanmean(a[np.isfinite(a)]<3) if np.isfinite(a).any() else '', 'start cells within 3: %.2f'%np.nanmean((a[s0[sel]])[np.isfinite(a[s0[sel]])]<3) if np.isfinite(a[s0[sel]]).any() else '','median signed gap',np.nanmedian(nd).round(1) if np.isfinite(nd).any() else '')
    allmin=np.nanmin(np.abs(np.stack(list(S.values()))),0); c=np.isfinite(allmin); print('   nearest of ANY trace within 3: %.3f of %d; new cells only %.3f'%((allmin[c]<3).mean(),c.sum(),(allmin[c&~s0[sel]]<3).mean()))
    best=max(S,key=lambda n:(np.abs(S[n][s0[sel]])<3).sum()); nd=np.full(st.shape,np.nan); nd[sel]=S[best]; im=np.zeros(st.shape+(3,),'u1'); im[st==1]=(70,70,90); im[st==2]=(150,150,0); a=np.abs(nd); im[a<3]=(40,170,60); im[(a>=3)&(a<8)]=(230,140,0); im[a>=8]=(220,40,40); e=s0&~(np.roll(s0,1,0)&np.roll(s0,-1,0)&np.roll(s0,1,1)&np.roll(s0,-1,1)); im[e]=(255,255,255); I=Image.fromarray(im).resize((900,720),0); ImageDraw.Draw(I).text((5,5),f'sheet {i} vs {best}: green on trace, orange 3-8, red >8 voxels, grey no trace, yellow bridged, white = start',fill=(255,255,0)); row.append(np.asarray(I)); R.append(row[0])
Image.fromarray(np.vstack(R)).save('gr/diag.png')
