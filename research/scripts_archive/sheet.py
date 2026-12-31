import glob,re,numpy as np,tifffile
from PIL import Image,ImageDraw
def load(f): a=tifffile.imread(f).astype('f'); a=a if a.ndim==2 else a[...,0]; return a
def pic(a,w):
    v=a[a>0]; lo,hi=(np.percentile(v,[2,99.7]) if v.size else (0,1)); return Image.fromarray((np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype('u1')).resize((w,int(a.shape[0]*w/a.shape[1])),Image.LANCZOS)
S={}
for f in sorted(glob.glob('ink/*.tif')): S.setdefault(re.search(r'0800-(\d+)',f)[1],[]).append(f)
for s,F in S.items():
    P=[]
    for f in F:
        a=load(f); m=re.search(r'\d{14}-([a-z0-9]+(-v\d)?)[^/]*$',f.split('135224-')[1]) ; n=m[1]; print(s,n,a.shape,a.dtype,round(float(a[a>0].mean()),1),'cm',[round(x*8.64e-4,1) for x in a.shape]); P.append((n,pic(a,900)))
    W=Image.new('L',(1820,sum(p.height+24 for _,p in P[::2])+30),60); y=[0,0]; d=ImageDraw.Draw(W)
    for i,(n,p) in enumerate(P): c=i%2; d.text((c*910+5,y[c]+4),f'{s} {n}',fill=255); W.paste(p,(c*910,y[c]+22)); y[c]+=p.height+24
    W.save(f'sheet_{s}.png')
for f in glob.glob('ctl/*.tif'): a=load(f); print('CTL',f[-80:],a.shape); pic(a,1800).save('ctl/'+str(abs(hash(f))%999)+'.png')
