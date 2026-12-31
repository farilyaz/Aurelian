import sys,os,numpy as np
from PIL import Image,ImageDraw
# rows = candidates; cols = fwd at depth -10,-5,0,+5,+10 then papyrus at 0
C=[c.split(',') for c in sys.argv[2:]]; s=330; I=Image.new('L',(6*s,len(C)*s)); D=ImageDraw.Draw(I)
for i,(k,l,y,x) in enumerate(C):
    l,y,x=int(l),int(y),int(x)
    for j,dl in enumerate((-10,-5,0,5,10,None)):
        fn=f'sa/{k}_{l+(dl or 0):03d}.npz'
        if not os.path.exists(fn): continue
        d=np.load(fn); a=(d['g'] if dl is None else d['f']).astype('f4'); y0=int(np.clip(y-300,0,max(0,a.shape[0]-600))); x0=int(np.clip(x-300,0,max(0,a.shape[1]-600))); a=a[y0:y0+600,x0:x0+600]
        a=np.clip((a-50)*1.4,0,255) if dl is None else np.clip((a/255-.25)/.45,0,1)*255
        I.paste(Image.fromarray(a.astype('u1')).resize((s-4,s-4)),(j*s,i*s)); D.text((j*s+4,i*s+4),f'{k[-4:]} L{l}{"" if dl is None else f" {dl:+d}"}',fill=255)
I.save(sys.argv[1])
