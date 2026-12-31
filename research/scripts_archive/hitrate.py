# random windows the size of one of my sheets (12.1 x 14.0 mm at 9.362 um) from published argus-v3 maps of scrolls outside its training list, shuffled and numbered
import numpy as np,glob,json
from PIL import Image,ImageDraw; Image.MAX_IMAGE_PIXELS=None
rng=np.random.default_rng(11); W=[]
src={'1447':sorted(glob.glob('p1447/w*.png')),'0306B':glob.glob('dl_tr/PHerc0306B*.tif')}
for s,fs in src.items():
    A=[np.asarray(Image.open(f).convert('L')) for f in fs]; px=.00864; h,w=int(12.1/px),int(14/px); p=np.array([(a>0).sum() for a in A],float); p/=p.sum(); n=0; tries=0; want=36 if s=='1447' else 12
    print(s,'segments',len(A),'cm2',round(sum((a>0).sum() for a in A)*(px/10)**2,1))
    while n<want and tries<5000:
        tries+=1; i=rng.choice(len(A),p=p); a=A[i]
        if a.shape[0]<=h or a.shape[1]<=w: continue
        y,x=rng.integers(0,a.shape[0]-h),rng.integers(0,a.shape[1]-w); c=a[y:y+h,x:x+w]
        if (c>0).mean()<.8: continue
        W.append((s,i,int(y),int(x),c)); n+=1
o=rng.permutation(len(W)); W=[W[i] for i in o]; json.dump([w[:4] for w in W],open('faint/hit_key.json','w'),default=int)
for q in range(2):
    O=Image.new('L',(6*330,4*290))
    for j,w in enumerate(W[q*24:q*24+24]): x=Image.fromarray(w[4]).resize((322,280)); ImageDraw.Draw(x).text((3,3),str(q*24+j),fill=255); O.paste(x,(j%6*330,j//6*290))
    O.save(f'faint/hit{q}.png')
