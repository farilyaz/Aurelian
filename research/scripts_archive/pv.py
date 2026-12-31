import sys,numpy as np
from PIL import Image,ImageDraw
f=sys.argv[1]; d=np.load(f); O=d['O']; ys,xs=np.where(d['SF']>0); a,b,c,e=ys.min(),ys.max(),xs.min(),xs.max(); s=d['SF'][a:b,c:e].astype('f4'); q=s[s>0]; lo,hi=np.percentile(q,[1,99.5]); s=np.clip((s-lo)/(hi-lo),0,1)*255
P=[O[0,a:b,c:e]*255,O[1,a:b,c:e]*255,s]; v=(b-a)<(e-c)*.8; g=np.full((8,e-c) if v else (b-a,8),255.); L=[P[0],g,P[1],g,P[2]]; I=(np.vstack if v else np.hstack)(L).astype('u1'); im=Image.fromarray(I); im.thumbnail((1900,1900),Image.LANCZOS); D=ImageDraw.Draw(im); w=im.width/I.shape[1]/9.612e-4; D.line((10,im.height-8,10+w,im.height-8),fill=255,width=3); im.save('of/view.png'); print(im.size,'max fwd',O[0].max(),'back',O[1].max())
