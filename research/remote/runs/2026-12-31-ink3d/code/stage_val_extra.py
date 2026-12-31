import json, numpy as np, sys
from pathlib import Path
sys.path.insert(0,'/workspace')
import stage_v2 as S
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT=Path('/workspace/ink3d'); LAB=ROOT/'labels'/'planes'; EXTRA=ROOT/'cache_val_extra'; EXTRA.mkdir(exist_ok=True)
man=json.load(open(ROOT/'cache_v2'/'manifest.json'))
out={}
for name in ['pherc0139-w016','pherc0814-46527','pherc1667-w029']:
    ink=np.load(LAB/f'{name}__inklabels.npy',mmap_mode='r'); sup=np.load(LAB/f'{name}__supervision_mask.npy',mmap_mode='r'); val=np.load(LAB/f'{name}__validation_mask.npy',mmap_mode='r')
    H,W=val.shape; T=128
    have=set(tuple(rc) for rc in [(e['r'],e['c']) for e in man['val_groups'][f'valmask:{name}']])
    miss=[]
    for r in range(H//T):
        for c in range(W//T):
            v=np.asarray(val[r*T:(r+1)*T,c*T:(c+1)*T]>0)
            if not v.any(): continue
            if (r,c) in have: continue
            s=np.asarray(sup[r*T:(r+1)*T,c*T:(c+1)*T]>0); i=np.asarray(ink[r*T:(r+1)*T,c*T:(c+1)*T]>0)
            if s.sum()==0 and i.sum()==0:
                miss.append((r,c,int(v.sum())))
    print(name,'extra tiles',miss,flush=True)
    if not miss: out[name]=[]; continue
    arr=np.memmap(EXTRA/f'{name}.npy',dtype=np.uint8,mode='w+',shape=(len(miss),21,128,128))
    pool=ThreadPoolExecutor(max_workers=8)
    futs=[pool.submit(S.fetch_tile,name,r,c,li) for li,(r,c,vp) in enumerate(miss)]
    ok=0
    for fut in as_completed(futs):
        sn,li,cube,status=fut.result()
        if cube is not None:
            arr[li]=cube; ok+=1; miss[li]=(miss[li][0],miss[li][1],miss[li][2],True)
        else:
            miss[li]=(miss[li][0],miss[li][1],miss[li][2],False); print('fail',name,li,status)
    arr.flush(); pool.shutdown()
    out[name]=[dict(r=r,c=c,val_px=vp,valid=(len(t)>3 and t[3])) for t in miss for r,c,vp in [t[:3]]]
    print(name,'staged ok',ok,'/',len(miss),flush=True)
json.dump(out,open(ROOT/'val_extra_groups.json','w'),indent=1)
print('DONE')
