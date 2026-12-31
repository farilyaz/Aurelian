import sys,glob,numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
def dog(g,a=9,b=60):
    ok=(g>70); w=lambda x,s:gaussian_filter(np.where(ok,x,0).astype('f4'),s)/np.maximum(gaussian_filter(ok.astype('f4'),s),.05); g=g.astype('f4'); return np.where(gaussian_filter((g>0).astype('f4'),9)>.9,w(g,a)-w(g,b),0)
if __name__=='__main__':
    k=sys.argv[1]; sel=[int(x) for x in sys.argv[2:]]; T=[(l,dog(np.load(f'sw/{k}_{l:03d}.npz')['g'])) for l in sel]
    v=np.load('ctl/w047.npy',mmap_mode='r'); c=dog(np.asarray(v[12:17]).mean(0)[:1696,:2256]); T.append(('CONTROL (has text)',c)); n=len(T); C=4; w=500; h=int(T[0][1].shape[0]*w/T[0][1].shape[1]); I=Image.new('L',(C*w,-(-n//C)*h)); D=ImageDraw.Draw(I)
    for i,(l,x) in enumerate(T): s=x[x!=0].std(); I.paste(Image.fromarray(np.clip(128+x/s*42,0,255).astype('u1')).resize((w,h),Image.LANCZOS),(i%C*w,i//C*h)); D.text((i%C*w+w//2,i//C*h+3),str(l),fill=255); print(l,'std',round(float(s),2))
    I.save(f'sw/{k}_bright.png')
