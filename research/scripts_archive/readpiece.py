# read ink on a grown piece: readpiece.py PIECE(bg/NAME) CTPATH [LIST index: adds the published ink map]  -> gi/P_NAME.npz, gi/P_NAME.png (forward | reversed | published map at the matching place)
import contextlib,io,sys,os,time,json
from inkrun import *
import render as RR
from shard import SVol
from scipy.ndimage import binary_closing,gaussian_filter,map_coordinates
from PIL import Image,ImageDraw; Image.MAX_IMAGE_PIXELS=None
nm,ct=sys.argv[1:3]; z=np.load(f'bg/{nm}.npz'); X=z['X'].astype('f8'); ok=z['st']>0; t=time.time()
def sm(A,ok,s): w=gaussian_filter(ok.astype('f8'),s); return np.stack([gaussian_filter(np.where(ok,A[...,c],0),s)/np.maximum(w,1e-9) for c in range(3)],-1),w
keep=binary_closing(np.pad(ok,6),iterations=3)[6:-6,6:-6]|ok; F,w=sm(X,ok,1.5); Y=np.where(ok[...,None],X,F); G,wg=sm(Y,keep,.8); Y=np.where((wg>.97)[...,None],G,Y); Y[~(keep&((w>.05)|ok))]=np.nan
r,c=np.nonzero(np.isfinite(Y[...,0])); a,b=(r.min(),r.max()+1),(c.min(),c.max()+1); Yc=Y[a[0]:a[1],b[0]:b[1]]
V=SVol(ct,lvl=0,cap=900,n=32); vs=V.sample; lim=np.array(V.shape)-3; V.sample=lambda P: vs(np.clip(P,1,lim)); fn=f'gi/P_{nm}_v.npy'; RR.render(V,Yc,half=10,up=20,out=fn,sign=-1); print('rendered',Yc.shape,round(time.time()-t),'s',flush=True)
v=np.load(fn,mmap_mode='r'); torch.mps.set_per_process_memory_fraction(.3)
with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
K=dict(P=256,stride=128,bs=2,start=2); f=infer(m,v,**K); torch.mps.empty_cache(); q=infer(m,v,rev=True,**K); u8=lambda a:(np.clip(a,0,1)*255).astype('u1'); g=np.asarray(v[8:13]).mean(0).astype('u1'); os.remove(fn); d=dict(f=u8(f),r=u8(q),g=g,a=np.array(a),b=np.array(b)); P=[d['f'],d['r']]; print('ink forward %.3f reversed %.3f of area above half'%((f>.5).mean(),(q>.5).mean()))
if len(sys.argv)>4:
    from scoregrid import score
    tf,r0,c0,s,_=json.load(open(sys.argv[3]))[int(sys.argv[4])][:5]; T=np.load(tf).astype(float); S,I=score(z['X'].astype(float),z['st'],T,r0+31,c0+36); np.save(f'gi/P_{nm}_I.npy',I); j=[tf[:-4]+'.tif',f"{tf.split('/')[0].replace('w','p')}/{tf[-8:-4]}.jpg",f"{tf.split('/')[0].replace('w','p')}/{tf[-8:-4]}.png"]; j=[x for x in j if os.path.exists(x)]
    if j:
        M=np.asarray(Image.open(j[0]).convert('L')).astype('f4'); u=T.shape[0]; w_=T.shape[1]; J=I[a[0]:a[1],b[0]:b[1]]; h_,w0=J.shape[:2]; yy,xx=np.meshgrid(np.linspace(0,h_-1,h_*20),np.linspace(0,w0-1,w0*20),indexing='ij'); k=np.isfinite(J).all(-1); C=[map_coordinates(np.where(k,J[...,e],0),[yy,xx],order=1) for e in(0,1)]; kk=map_coordinates(k.astype('f4'),[yy,xx],order=1)>.99; pub=np.where(kk,map_coordinates(M,[(C[0]+.5)*M.shape[0]/u-.5,(C[1]+.5)*M.shape[1]/w_-.5],order=1),0).astype('u1'); d['pub']=pub; P.append(pub); d['S']=S[a[0]:a[1],b[0]:b[1]]
np.savez_compressed(f'gi/P_{nm}.npz',**d); h=np.hstack(P); Image.fromarray(h).resize((h.shape[1]//4,h.shape[0]//4),Image.BOX).save(f'gi/P_{nm}.png'); print(nm,'done',round(time.time()-t),'s',flush=True)
