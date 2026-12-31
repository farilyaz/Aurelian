import numpy as np
from PIL import Image,ImageDraw
W,H=600,520; C=Image.new('RGB',(4*W+12,2*(H+20)),(90,90,90)); D=ImageDraw.Draw(C)
for j,(o,i,n) in enumerate((('0483A_3Ns',12,'R0483A_0Ns'),('0175B_4Ns',3,'R0175B_0Ns'))):
    S=np.load(f'st/{n}_sh.npy'); h,w=S.shape[1:]; d=np.median(S[:,h//2-6:h//2+7,w//2-6:w//2+7],(1,2)); q=np.argsort(abs(d-110))[:3]; print(n,'sheet depths at centre',np.round(d),'nearest',q)
    def put(k,s,x,t):
        z=np.load(f's4/{k}_{s:02d}.npz'); a=z['f'].astype('f4'); D.text((x+3,j*(H+20)+3),t,fill=(255,255,255)); C.paste(Image.fromarray(a.astype('u1')).resize((W,H),Image.LANCZOS),(x,j*(H+20)+18))
        return z
    put(o,i,0,f'original {o} sheet {i}')
    for m,s in enumerate(q): put(n,int(s),(m+1)*(W+4),f're-trace {n} sheet {s}, {d[s]-110:+.0f} layers from the marks')
C.save('s4/r3_retrace.png')
