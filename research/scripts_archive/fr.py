import numpy as np,glob,sys
from PIL import Image,ImageDraw
K=sys.argv[1:]; w=333; h=int(w*1296/1496); I=Image.new('L',(6*w,len(K)*4*h),0); D=ImageDraw.Draw(I)   # per patch: rows = back x2, fwd x2? -> best 6 depths by backward signal, back over fwd, then best fwd depths
for q,k in enumerate(K):
    A=sorted(glob.glob(f'sa/{k}_[0-9]*.npz')); Z=[(a,np.load(a)) for a in A]; B=[(a,d) for a,d in Z if d['r'].size]; G=sorted(Z,key=lambda t:-(t[1]['f']>153).mean())
    P=[]; 
    for t in G:
        if all(abs(int(t[0][-7:-4])-int(p[0][-7:-4]))>9 for p in P): P.append(t)
        if len(P)==12: break
    def put(a,x,r,c,s): I.paste(Image.fromarray((np.clip((x/255.-.25)/.45,0,1)*255).astype('u1')).resize((w,h)),(c*w,(q*4+r)*h)); D.text((c*w+4,(q*4+r)*h+3),f'{k} {a[-7:-4]} {s}',fill=255)
    for n,(a,d) in enumerate(sorted(B,key=lambda t:-(t[1]['r']>153).mean())[:6]): put(a,d['r'],0,n,'BACK'); put(a,d['f'],1,n,'fwd')
    for n,(a,d) in enumerate(P): put(a,d['f'],2+n//6,n%6,'fwd top')
I.save('sa/fr.png'); print(I.size)
