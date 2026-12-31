import numpy as np,glob
from PIL import Image,ImageDraw
import sys
fs=[f for f in sorted(glob.glob('gi/P_q*n.npz'))]
P=4
for s in range(0,len(fs),P):
    rows=[]
    for f in fs[s:s+P]:
        z=np.load(f);ims=[]
        for k in 'fr':
            a=np.nan_to_num(z[k].astype(float));a=a/255 if a.max()>1.5 else a
            im=Image.fromarray((np.clip(a,0,1)*255).astype('uint8')).resize((a.shape[1]//3,a.shape[0]//3),Image.BOX);ims.append(im)
        w=sum(i.width for i in ims)+10;h=ims[0].height+16
        c=Image.new('L',(w,h),70);x=0
        for i in ims:c.paste(i,(x,16));x+=i.width+10
        ImageDraw.Draw(c).text((3,2),f[5:-4],fill=255);rows.append(c)
    cw=max(r.width for r in rows);W=2*cw+10
    H1=max(r.height for r in rows[:2]);H2=max([r.height for r in rows[2:]] or [0])
    S=Image.new('L',(W,H1+H2+10))
    for i,r in enumerate(rows):S.paste(r,((i%2)*(cw+10),(i//2)*(H1+10)))
    S.save(f'gi/sheetn_{s//P}.png');print(s//P,S.size,[f[5:-4] for f in fs[s:s+P]])
