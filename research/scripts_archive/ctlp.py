from inkrun import *
import tifffile
from PIL import Image
v=np.load('ctl/w047_24.npy',mmap_mode='r'); n=2304; p=np.asarray(v[2:106]).reshape(26,4,n//4,4,n//4,4).mean((1,3,5)).astype('u1') if False else np.stack([np.asarray(v[2+4*i:6+4*i]).astype('f4').mean(0).reshape(n//4,4,n//4,4).mean((1,3)) for i in range(26)]).astype('u1')
a=tifffile.imread('ctl/w047_ref.tif'); a=a if a.ndim==2 else a[...,0]; g=a[11230:11230+n,15720:15720+n].astype('f4').reshape(n//4,4,n//4,4).mean((1,3)); m=load(); m2=load(R+'model/s42_20k.pth'); O=[]
for s in (2,3,4,5,6): f=infer(m,p,start=s,stride=32); O.append(f); print('start',s,'corr s43',round(float(np.corrcoef(f.ravel(),g.ravel())[0,1]),3))
t=time.time(); f=np.mean(O,0); b=np.mean([infer(m2,p,start=s,stride=32) for s in(3,4,5)],0); r=infer(m,p,start=4,rev=True,stride=32); print('mean corr',round(float(np.corrcoef(f.ravel(),g.ravel())[0,1]),3),'s42',round(float(np.corrcoef(b.ravel(),g.ravel())[0,1]),3),'both',round(float(np.corrcoef((f+b).ravel(),g.ravel())[0,1]),3),'reversed',round(float(np.corrcoef(r.ravel(),g.ravel())[0,1]),3))
u=lambda x:(np.clip((x-.2)/.6,0,1)*255).astype('u1'); Image.fromarray(np.hstack([u(f),u(b),u(r),np.clip(g/g.max()*255,0,255).astype('u1')])).save('ctl/pooled.png')
