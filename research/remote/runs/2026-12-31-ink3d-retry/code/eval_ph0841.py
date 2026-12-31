#!/usr/bin/env python3
"""Cross-scroll test of Ink3D on PHerc0841 w00 (scroll never seen in training) using streamed public buckets chunks."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, requests
from requests.adapters import HTTPAdapter
try:
    import numcodecs
except Exception:
    numcodecs = None
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_v2 as T

BASE='https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/841/w00/'
SURF='w00.zarr/0/'
INK='w00_inklabels_v2.zarr/0/'
MASK='w00_validation_mask_v2.zarr/0/'
SUP='w00_supervision_mask_v2.zarr/0/'

_s=requests.Session(); _s.mount('https://',HTTPAdapter(pool_connections=8,pool_maxsize=8))
def get(url):
    for attempt in range(5):
        try:
            r=_s.get(url,timeout=60)
            if r.status_code==200: return r.content
            if r.status_code==404: return None
            time.sleep(0.5*(2**attempt))
        except Exception:
            time.sleep(0.5*(2**attempt))
    raise RuntimeError('fetch failed '+url)

def fetch_chunk(kind, r, c):
    if kind=='surface':
        raw=get(BASE+SURF+f'0.{r}.{c}')
        return np.zeros((65,128,128),np.uint8) if raw is None else np.frombuffer(raw,dtype=np.uint8).reshape(65,128,128)
    elif kind=='ink':
        raw=get(BASE+INK+f'0/{r}/{c}')
        if raw is None: return np.zeros((65,128,128),np.uint8)
        codec=numcodecs.get_codec({'blocksize':0,'clevel':3,'cname':'zstd','id':'blosc','shuffle':2})
        return np.frombuffer(codec.decode(raw),dtype=np.uint8).reshape(65,128,128)
    elif kind=='mask':
        raw=get(BASE+MASK+f'0/{r}/{c}')
        if raw is None: return np.zeros((65,128,128),np.uint8)
        codec=numcodecs.get_codec({'blocksize':0,'clevel':3,'cname':'zstd','id':'blosc','shuffle':2})
        return np.frombuffer(codec.decode(raw),dtype=np.uint8).reshape(65,128,128)
    elif kind=='sup':
        raw=get(BASE+SUP+f'0/{r}/{c}')
        if raw is None: return np.zeros((65,128,128),np.uint8)
        codec=numcodecs.get_codec({'blocksize':0,'clevel':3,'cname':'zstd','id':'blosc','shuffle':2})
        return np.frombuffer(codec.decode(raw),dtype=np.uint8).reshape(65,128,128)
    raise ValueError(kind)

def crop_cube_and_label(oy, ox, kind='mask'):
    """oy,ox multiples of 512 native (4.68um). Returns 4 target cubes (21,128,128) and label/valid masks (4x128x128)."""
    cubes=[]; labs=[]; vals=[]; nativelabs=[]; nativevals=[]
    rbase=oy//128; cbase=ox//128
    # build 512x512 native surface + label + mask for this crop
    surf=np.zeros((65,512,512),np.uint8); ink=np.zeros((512,512),np.uint8); mask=np.zeros((512,512),np.uint8)
    for dy in range(4):
        for dx in range(4):
            sc=fetch_chunk('surface',rbase+dy,cbase+dx)
            surf[:,dy*128:(dy+1)*128,dx*128:(dx+1)*128]=sc
            ic=fetch_chunk('ink',rbase+dy,cbase+dx)[32]
            ink[dy*128:(dy+1)*128,dx*128:(dx+1)*128]=ic
            mc=fetch_chunk(kind,rbase+dy,cbase+dx)[32]
            mask[dy*128:(dy+1)*128,dx*128:(dx+1)*128]=mc
    # z-pool planes 11..52 -> 21, then XY 2x2 mean -> 128x128 target tiles
    pooled=np.rint(surf[11:53].reshape(21,2,512,512).mean(axis=1)).astype(np.float32)
    xy=pooled.reshape(21,256,2,256,2).mean(axis=(2,4))  # 21,256,256 float
    xy=np.rint(xy).astype(np.uint8)
    # labels/masks down to 256x256 target-res then split 4 tiles of 128x128
    lab256=(ink.reshape(256,2,256,2).mean(axis=(1,3))>=0.5).astype(np.uint8)
    val256=(mask.reshape(256,2,256,2).min(axis=(1,3))>0).astype(np.uint8)
    valany=(mask.reshape(256,2,256,2).max(axis=(1,3))>0).astype(np.uint8)
    for ty in range(2):
        for tx in range(2):
            cubes.append(xy[:,ty*128:(ty+1)*128,tx*128:(tx+1)*128])
            labs.append(lab256[ty*128:(ty+1)*128,tx*128:(tx+1)*128])
            vals.append(val256[ty*128:(ty+1)*128,tx*128:(tx+1)*128])
            nativelabs.append((lab256[ty*128:(ty+1)*128,tx*128:(tx+1)*128],valany[ty*128:(ty+1)*128,tx*128:(tx+1)*128]))
    return cubes,labs,vals,nativelabs

@torch.no_grad()
def predict(models, cubes, device, tta=True):
    xs=[T.normalize_crop(c[2:19]) for c in cubes]
    x=np.stack(xs)
    acc=None
    views=[(x,())] if not tta else [(x,()),(x[:,:,:,::-1],(2,)),(x[:,:,::-1,:],(1,)),(x[:,:,::-1,::-1],(1,2))]
    for m in models:
        for xv,inv_axes in views:
            xt=torch.from_numpy(np.ascontiguousarray(xv)).unsqueeze(1).to(device)
            if device.type=='cuda':
                with torch.amp.autocast('cuda',dtype=torch.float16): logits=m(xt)
            else: logits=m(xt)
            p=torch.sigmoid(logits.float()).cpu().numpy()
            if inv_axes: p=np.flip(p,axis=tuple(a+1 for a in inv_axes))
            acc=p if acc is None else acc+p
    return acc/(len(models)*len(views))

def metrics(y,p):
    y=y.astype(np.uint8)
    if y.sum()==0 or y.sum()==len(y): return dict(n=int(len(y)),pos=int(y.sum()))
    return dict(n=int(len(y)),pos=int(y.sum()),prevalence=float(y.mean()),ap=float(average_precision_score(y,p)),auroc=float(roc_auc_score(y,p)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(Path.home()/'Documents/ChatGPT/HerculaneumScrolls/submission/remote/runs/2026-12-30-841-prospective/report.json'))
    ap.add_argument('--mask-kind', default='mask', choices=['mask','sup'])
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    args=ap.parse_args()
    device=torch.device('cpu') if args.cpu or not torch.cuda.is_available() else torch.device('cuda')
    models=[]
    for ckpt in args.ckpts:
        ck=torch.load(ckpt,map_location='cpu',weights_only=False)
        m=T.build_model(ck['model_cfg']).to(device); m.load_state_dict(ck['model_state']); m.eval(); models.append(m)
    rep=json.load(open(args.protocol))
    origins=[t['origin_native_yx'] for t in rep.get('tiles',[])]
    print('origins',origins,flush=True)
    out={'ckpts':args.ckpts,'mask_kind':args.mask_kind,'tta':not args.no_tta,'crops':{},'origins':origins}
    all_y=[];all_p=[]
    for oy,ox in origins:
        t0=time.time()
        cubes,labs,vals,_=crop_cube_and_label(oy,ox,kind=args.mask_kind)
        probs=predict(models,cubes,device,tta=not args.no_tta)
        y=np.concatenate([l[v>0] for l,v in zip(labs,vals)])
        p=np.concatenate([pr[v>0] for pr,v in zip(probs,vals)])
        m=metrics(y,p)
        out['crops'][f'{oy}_{ox}']=m
        all_y.append(y);all_p.append(p)
        print(f'crop {oy},{ox}: n={m.get("n")} pos={m.get("pos")} AP={m.get("ap",float("nan")):.4f} AUROC={m.get("auroc",float("nan")):.4f} t={time.time()-t0:.1f}s',flush=True)
    y=np.concatenate(all_y);p=np.concatenate(all_p)
    out['pooled']=metrics(y,p)
    out['crop_macro_ap']=float(np.mean([m['ap'] for m in out['crops'].values() if 'ap' in m])) if any('ap' in m for m in out['crops'].values()) else None
    out['crop_macro_auroc']=float(np.mean([m['auroc'] for m in out['crops'].values() if 'auroc' in m])) if any('auroc' in m for m in out['crops'].values()) else None
    Path(args.out).write_text(json.dumps(out,indent=1))
    print('POOLED',out['pooled'],'macro_AP',out['crop_macro_ap'],'macro_AUROC',out['crop_macro_auroc'])

if __name__=='__main__': main()
