import sys,glob,numpy as np
from PIL import Image,ImageDraw
k=sys.argv[1]; mode=sys.argv[2] if len(sys.argv)>2 else 'f'; A=sorted(glob.glob(f'sa/{k}_[0-9]*.npz')); L=[int(a[-7:-4]) for a in A]; sel=[int(x) for x in sys.argv[3:]] ; T=[]
for a,l in zip(A,L):
    if sel and l not in sel: continue
    d=np.load(a); x=d[mode]
    if x.size==0: continue
    x=x.astype('f4'); x=np.clip((x/255-.25)/.45,0,1)*255 if mode!='g' else np.clip((x-60)*1.6,0,255); T.append((l,x.astype('u1')))
n=len(T); c=min(6 if n>12 else 4 if n>6 else 3 if n>1 else 1,n); r=-(-n//c); w=2000//c; h=int(T[0][1].shape[0]*w/T[0][1].shape[1]); I=Image.new('L',(c*w,r*h)); D=ImageDraw.Draw(I)
for i,(l,x) in enumerate(T): I.paste(Image.fromarray(x).resize((w,h),Image.LANCZOS),(i%c*w,i//c*h)); D.text((i%c*w+w//2,i//c*h+2),str(l),fill=255)
s=w/T[0][1].shape[1]/9.612e-4; D.line((5,h-5,5+s,h-5),fill=255,width=2); I.save(f'sa/{k}_{mode}.png'); print(I.size,n)
