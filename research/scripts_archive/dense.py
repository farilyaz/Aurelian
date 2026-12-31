import sys,numpy as np
from PIL import Image,ImageDraw
from sweep import layers,D
import sweep
T=[]
for l in range(30,300,12):
    v=layers(l,half=6); m=v.max(0).astype('f4'); T.append((l,m)); print(l,'share>200',round(float((m[m>0]>200).mean()),4),flush=True)
c=5; w=400; h=int(T[0][1].shape[0]*w/T[0][1].shape[1]); I=Image.new('L',(c*w,-(-len(T)//c)*h)); d=ImageDraw.Draw(I)
for i,(l,m) in enumerate(T): I.paste(Image.fromarray(np.clip((m-110)*1.75,0,255).astype('u1')).resize((w,h),Image.LANCZOS),(i%c*w,i//c*h)); d.text((i%c*w+w//2,i//c*h+2),str(l),fill=255)
I.save(f'sw/{sys.argv[1]}_dense.png'); print(I.size)
