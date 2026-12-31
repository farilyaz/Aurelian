import sys,numpy as np,os
from PIL import Image,ImageDraw
def u(x,ok,lo=.2,hi=.75): return (np.clip((x.astype('f4')-lo)/(hi-lo),0,1)*255*ok).astype('u1')
for k in sys.argv[1:]:
    d=np.load(f'o1203/{k}.npz'); f,r,g=d['f'],d['r'],d['g']; ok=f>0; q=g[ok]; G=(np.clip((g-np.percentile(q,1))/(np.percentile(q,99)-np.percentile(q,1)+1e-6),0,1)*255*ok).astype('u1')
    w=940; h=int(f.shape[0]*w/f.shape[1]); I=Image.new('L',(2*w,2*h),0)
    for a,p in ((u(f,ok),(0,0)),(u(r,ok),(w,0)),(G,(0,h))): I.paste(Image.fromarray(a).resize((w,h),Image.LANCZOS),p)
    D=ImageDraw.Draw(I); s=w/f.shape[1]/9.362e-4; D.text((5,5),f'{k} forwards',fill=255); D.text((w+5,5),'backwards (control)',fill=255); D.text((5,h+5),'scan surface',fill=255); D.line((20,h-15,20+s,h-15),fill=255,width=4); D.text((25+s,h-20),'1 cm',fill=255); I.save(f'o1203/{k}.png'); print(k,f.shape)
