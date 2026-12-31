from canon import *
import tifffile
from PIL import Image
v=np.load('ctl/w047_24.npy',mmap_mode='r'); m=loadc(); t=time.time(); p=inferc(m,v[:,:512,:512]); print('9 tiles s',round(time.time()-t,1),flush=True)
v=v[:,:1536,:2304]; t=time.time(); p=inferc(m,v); print('all s',round(time.time()-t,1),'nan',np.isnan(p).sum())
a=tifffile.imread('ctl/w047_ref.tif'); a=a if a.ndim==2 else a[...,0]; g=a[11230:11230+1536,15720:15720+2304].astype('f'); print('match with published map',round(float(np.corrcoef(p[::4,::4].ravel(),g[::4,::4].ravel())[0,1]),4)); np.savez_compressed('ctl/canon.npz',p=p.astype('f2'),g=g)
Image.fromarray(np.vstack([(p*255).astype('u1'),np.clip(g/g.max()*255,0,255).astype('u1')])).resize((1152,1536)).save('ctl/canon.png')
