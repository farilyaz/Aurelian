import sys
from levels import *
from PIL import Image,ImageDraw
k=sys.argv[1]; St=Stack(k); S=np.load(f'st/{k}.npy',mmap_mode='r'); D,H,W=S.shape; L=list(range(24,D-40,16)); im=[]
yy,xx=np.mgrid[:H//2,:W//2]
for l in L:
    h=gaussian_filter(np.asarray(St.M[l]),.8); hh=map_coordinates(h,np.stack([(yy*2-1.)/4,(xx*2-1.)/4]),order=1,mode='nearest'); a=np.zeros(yy.shape,'f4')
    zi=np.clip(np.rint(hh).astype(int),1,D-2)
    for o in(-1,0,1): a+=np.asarray(S)[zi+o,yy*2,xx*2]
    a/=3; im.append(np.clip((a-60)*1.7,0,255).astype('u1'))
c=5; r=-(-len(L)//c); w,h=W//2,H//2; I=Image.new('L',(c*w,r*h)); d=ImageDraw.Draw(I)
for i,a in enumerate(im): I.paste(Image.fromarray(a),(i%c*w,i//c*h)); d.text((i%c*w+w//2,i//c*h+3),f'level {L[i]}',fill=255)
I.thumbnail((2000,2000)); I.save(f'st/{k}_lv.png'); print(I.size,len(L))
