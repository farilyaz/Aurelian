import sys,numpy as np
from PIL import Image,ImageDraw
def u(x,ok,lo=.2,hi=.75): return (np.clip((x.astype('f4')-lo)/(hi-lo),0,1)*255*ok).astype('u1')
for k in sys.argv[1:]:
    d=np.load(f'os/{k}.npz'); f,r,b,g=[d[x] for x in 'frbg']; ok=g>0; q=g[ok]; l,h0=np.percentile(q,[1,99.5]); G=(np.clip((g-l)/(h0-l),0,1)*255*ok).astype('u1')
    w=950; h=int(f.shape[0]*w/f.shape[1]); I=Image.new('L',(2*w,2*h))
    D=ImageDraw.Draw(I); s=w/f.shape[1]/9.612e-4
    for a,p,t in ((u(f,ok),(0,0),k+' forwards'),(u(b,ok),(w,0),'second model version'),(u(r,ok),(0,h),'backwards (control)'),(G,(w,h),'scan surface')): I.paste(Image.fromarray(a).resize((w,h),Image.LANCZOS),p); D.text((p[0]+5,p[1]+5),t,fill=255); D.line((p[0]+20,p[1]+h-15,p[0]+20+s,p[1]+h-15),fill=255,width=4)
    I.save(f'os/{k}.png'); print(k,f.shape)
