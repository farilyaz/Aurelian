import json,io,os,re,numpy as np
from render import get
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
m=json.load(open('meta/all.json'))['samples']; elig='0125 0175A 0175B 0191 0257 0268 0483A 0483B 0490A 0490B 0800 0813 0826 1203 1218 1545'.split()
for s in elig:
    g=m.get('PHerc'+s,{}).get('segments',{}); ink=[p['origins'][0]['path'] for x in g.values() for p in x['data'] if p['type']=='ink-detection']; print(s,'segments',len(g),'ink maps',len(ink))
for k,x in sorted(m['PHerc0800']['segments'].items()):
    for d in x['data']:
        p=(d.get('origins') or [{}])[0].get('path','')
        if d['type']=='ink-detection' and 'argus-v3' in p:
            f=f"dl_0800/{k[:14]}.tif"
            if not os.path.exists(f): open(f,'wb').write(get(p))
            im=Image.open(f); a=np.asarray(im.convert('L')); print(k[:60],a.shape,os.path.getsize(f)//10**6,'MB bright share',round(float((a[a>0]>153).mean()),4)); im.convert('L').resize((a.shape[1]//4,a.shape[0]//4)).save(f[:-4]+'.png')
