import sys,numpy as np
from PIL import Image,ImageDraw
k=sys.argv[1]; L=sys.argv[2:]; w=400; h=int(w*1296/1496); I=Image.new('L',(5*w,len(L)*h)); D=ImageDraw.Draw(I)
for i,l in enumerate(L):
    d=np.load(f'ss/{k}_{int(l):03d}.npz'); q=np.load(f'sa/{k[1:]}_{int(l):03d}.npz')['f']
    for j,(n,x) in enumerate((('argus 9um',q),('argus sharp',d['a']),('s43 sharp',d['f']),('s42 sharp',d['f2']),('papyrus',d['g']))):
        x=x.astype('f4'); x=np.clip((x-60)*1.6,0,255) if n=='papyrus' else np.clip((x/255-.25)/.45,0,1)*255; I.paste(Image.fromarray(x.astype('u1')).resize((w,h),Image.LANCZOS),(j*w,i*h)); D.text((j*w+4,i*h+4),f'{n} L{l}',fill=255)
I.save(f'ss/{k}.png')
