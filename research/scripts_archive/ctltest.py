import sys; sys.path.insert(0,'/private/tmp/claude-501/s/203288816094/scratchpad/scroll')
from inkrun import *
import tifffile
from PIL import Image
v=np.load(R+'ctl/w047.npy',mmap_mode='r'); m=load(); t=time.time(); f=infer(m,v); print('fwd s',round(time.time()-t)); r=infer(m,v,rev=True)
a=tifffile.imread(R+'ctl/w047_ref.tif'); a=a if a.ndim==2 else a[...,0]; print('ref',a.shape,'ratio',a.shape[0]/5840,a.shape[1]/8440)
k=a.shape[0]/5840; c=a[int(1536*k):int(4096*k),int(2944*k):int(5504*k)]; g=np.asarray(Image.fromarray(c.astype('f')).resize((2560,2560),Image.BOX))
np.savez_compressed(R+'ctl/w047_out.npz',f=f,r=r,g=g)
for n,x in (('fwd',f),('rev',r)): print(n,'range',x.min(),x.max(),'corr with sharper-scan map',round(float(np.corrcoef(x[::4,::4].ravel(),g[::4,::4].ravel())[0,1]),3))
s=np.roll(g,700,1); print('shifted control',round(float(np.corrcoef(f[::4,::4].ravel(),s[::4,::4].ravel())[0,1]),3))
u=lambda x:(np.clip((x-np.percentile(x,1))/(np.percentile(x,99.5)-np.percentile(x,1)),0,1)*255).astype('u1')
Image.fromarray(np.hstack([u(f),u(r),u(g)])).resize((2100,700),Image.LANCZOS).save(R+'ctl/w047.png')
