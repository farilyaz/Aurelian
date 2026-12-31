import sys,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
_a=sys.argv; sys.argv=_a[:2]; from sweep import layers; sys.argv=_a
import sweep
k=sys.argv[1]; C=[tuple(map(int,c.split(','))) for c in sys.argv[2:]]; s=480; I=Image.new('L',(4*s,len(C)*s)); d=ImageDraw.Draw(I); z=5.75
for i,(l,px,py) in enumerate(C):
    y,x=int(py*z),int(px*z)
    for j,dl in enumerate((-4,0,4,8)):
        v=layers(l+dl,half=3); m=gaussian_filter(v.astype('f4').mean(0),1.5); y0=int(np.clip(y-300,0,max(0,m.shape[0]-600))); x0=int(np.clip(x-300,0,m.shape[1]-600)); I.paste(Image.fromarray(np.clip((m[y0:y0+600,x0:x0+600]-70)*1.9,0,255).astype('u1')).resize((s-4,s-4)),(j*s,i*s)); d.text((j*s+4,i*s+4),f'L{l+dl} y{y0} x{x0}  5.8 mm wide',fill=255)
I.save(f'sw/{k}_dz.png')
