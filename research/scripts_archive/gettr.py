# traces and published argus-v3 maps of readable scrolls -> dl_tr/<scroll>_<seg>.{tif,npy}
import json,io,os,re,numpy as np,tifffile
from render import get
from PIL import Image,ImageDraw; Image.MAX_IMAGE_PIXELS=None
m=json.load(open('meta/all.json'))['samples']; T=[]; L=[]
for s in('PHerc0814','PHerc0009B','PHerc0306B','PHerc0211','PHerc0343P'):
    vols=[d['origins'][0]['path'] for v in m[s]['volumes'].values() for d in v['data'] if 'zarr' in d['type']]
    for k,x in sorted(m[s]['segments'].items()):
        o=[(d['type'],(d.get('origins') or [{}])[0].get('path','')) for d in x['data']]; ink=[p for t,p in o if t=='ink-detection' and 'argus-v3' in p]
        if not ink: continue
        vid=re.search(r'volume-(\d{14})',ink[0]).group(1); tr=[p for t,p in o if t=='tifxyz-transformed' and vid in p]; v=[p for p in vols if vid in p]
        if not tr or not v: print(s,k[:30],'no trace or volume',len(tr),vols[:2]); continue
        b=f'dl_tr/{s}_{k[:14]}'
        if not os.path.exists(b+'.tif'): open(b+'.tif','wb').write(get(ink[0]))
        if not os.path.exists(b+'.npy'): X=np.stack([tifffile.imread(io.BytesIO(get(tr[0]+c+'.tif'))) for c in 'zyx'],-1).astype('f4'); X[(X<=0).any(-1)]=np.nan; np.save(b+'.npy',X)
        im=Image.open(b+'.tif').convert('L'); a=np.asarray(im); X=np.load(b+'.npy',mmap_mode='r'); cm=float((a>0).sum())*(9.362e-4 if '9.36' in tr[0] else 8.64e-4)**2; print(s,k[:14],a.shape,X.shape,'cm2 %.1f bright %.3f'%(cm,(a[a>0]>153).mean()),v[0].split('/')[-2][:70],flush=True); L.append(dict(b=b,scroll=s,vol=v[0],cm=cm)); y=im.copy(); y.thumbnail((640,420)); ImageDraw.Draw(y).text((3,3),b[13:],fill=255); T.append(y)
json.dump(L,open('dl_tr/list.json','w')); n=3
O=Image.new('L',(650*n,430*(-(-len(T)//n))))
for j,t in enumerate(T): O.paste(t,(j%n*650,j//n*430))
O.save('dl_tr/all_.jpg'); print(O.size)
