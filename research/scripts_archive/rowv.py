import sys,numpy as np
from PIL import Image,ImageDraw
L=int(sys.argv[1]); d=np.load(f'ol/1203_0_c47_32_L{L:03d}s.npz') if __import__('os').path.exists(f'ol/1203_0_c47_32_L{L:03d}s.npz') else np.load('ol/partd.npz'); O=d['O'].astype('f4'); h,w=O.shape[1:]; c=np.load(f'sa/1203_0_{L:03d}.npz')['f'][376:376+h,256:256+w]
P=[('argus',c),('strong forward',O[0]*255),('strong BACKWARD',O[1]*255),('papyrus',np.clip((d['SF'].astype('f4')-60)*1.6,0,255))]; W=1000; H=int(W*h/w); I=Image.new('L',(2*W,2*H)); D=ImageDraw.Draw(I)
for i,(t,x) in enumerate(P):
    x=x.astype('f4'); x=x if i==3 else np.clip((x/255-.1)/.7,0,1)*255; I.paste(Image.fromarray(x.astype('u1')).resize((W,H),Image.LANCZOS),(i%2*W,i//2*H)); D.text((i%2*W+5,i//2*H+5),t,fill=255)
I.save('ol/row.png'); print(O.shape,'fwd>.5',(O[0]>.5).mean(),'rev>.5',(O[1]>.5).mean(),'corr',np.corrcoef(O[0].ravel(),c.ravel())[0,1])
