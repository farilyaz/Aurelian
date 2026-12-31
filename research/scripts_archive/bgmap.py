# where does a grown sheet leave the trace: signed distance map (white on sheet, red/blue off, dark = no trace there), bgmap.py LIST PREFIX ids
import json,sys,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw
L=json.load(open(sys.argv[1])); ids=[int(x) for x in sys.argv[3].split(',')]; R=[]
for i in ids:
    X=np.load(L[i][0]).astype(float); z=np.load(f'bg/{sys.argv[2]}{i}.npz'); G,st=z['X'].astype(float),z['st']; m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9; yy,xx=np.meshgrid(np.linspace(0,X.shape[0]-1,X.shape[0]*3),np.linspace(0,X.shape[1]-1,X.shape[1]*3),indexing='ij'); T=np.stack([map_coordinates(X[...,k],[yy,xx],order=1) for k in range(3)],-1); T=T[np.isfinite(T).all(-1)]; sel=(st>0)&np.isfinite(m).all(-1); d,j=cKDTree(T).query(G[sel],distance_upper_bound=60); ok=np.isfinite(d); V=np.full((sel.sum(),3),np.nan); V[ok]=G[sel][ok]-T[j[ok]]; s=(V*m[sel]).sum(-1); lat=np.sqrt(np.maximum((V**2).sum(-1)-s**2,0)); s[~(lat<10)]=np.nan; S=np.full(st.shape,np.nan); S[sel]=s
    q=np.clip(np.nan_to_num(S)/12,-1,1); C=np.stack([1-np.maximum(-q,0),1-np.abs(q),1-np.maximum(q,0)],-1)*255; C[~np.isfinite(S)]=[70,70,40]; C[st==0]=0; B=np.zeros(st.shape+(3,)); B[st==1]=230; B[st==2]=[230,140,40]; K=np.hstack([C,B]).astype('u1'); im=Image.fromarray(K).resize((K.shape[1]*4,K.shape[0]*4),0); ImageDraw.Draw(im).text((4,4),f'{i} {L[i][3]} signed distance (full colour 12 voxels) | crest white, bridged orange',fill=(255,255,0)); R.append(np.asarray(im)); f=s[np.isfinite(s)]; print(i,'percentiles 5 25 50 75 95',np.round(np.percentile(f,[5,25,50,75,95]),1),'|within 4: %.3f 5: %.3f'%((abs(f)<4).mean(),(abs(f)<5).mean()))
Image.fromarray(np.vstack(R)).save('bg/map.png')
