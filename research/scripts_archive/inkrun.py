import sys,types,time,numpy as np,torch
R='/private/tmp/claude-501/s/203288816094/scratchpad/scroll/'; V=R+'code/villa/'
p=types.ModuleType('vesuvius'); p.__path__=[V+'vesuvius/src/vesuvius']; sys.modules['vesuvius']=p
sys.path.insert(0,V+'ink-detection')
def load(ck=R+'model/s43_20k.pth',dev='mps'):
    from koine_machines.models.make_model import make_model
    c=torch.load(ck,map_location='cpu',weights_only=True); cfg=c['config']; cfg['model_type']='vesuvius_unet_3d_stem_2d'
    m=make_model(cfg); r=m.load_state_dict(c['model'],strict=False); print('missing',len(r.missing_keys),r.missing_keys[:3],'unexpected',len(r.unexpected_keys),flush=True)
    return m.eval().to(dev)
def norm(b):  # same steps as the project's normalize_robust: clip 1-99 pct, median, MAD
    from vesuvius.image_proc.intensity.normalization import normalize_robust
    return normalize_robust(b)
@torch.no_grad()
def infer(m,v,start=None,rev=False,stride=64,bs=24,dev='mps',tta=False,P=128):
    D,H,W=v.shape; s=(D//2-8) if start is None else start; v=v[s:s+17]; v=v[::-1] if rev else v
    w=np.outer(np.hanning(P+2)[1:-1],np.hanning(P+2)[1:-1]).astype('f'); o=np.zeros((H,W),'f'); c=np.zeros((H,W),'f')
    pos=[(y,x) for y in list(range(0,H-P,stride))+[H-P] for x in list(range(0,W-P,stride))+[W-P] if (v[8,y:y+P,x:x+P]>0).mean()>.3]
    for i in range(0,len(pos),bs):
        q=pos[i:i+bs]; t=torch.from_numpy(np.stack([norm(np.ascontiguousarray(v[:,y:y+P,x:x+P])) for y,x in q])[:,None]).float().to(dev); out=0; F=[(),(3,),(4,),(3,4)] if tta else [()]
        for f in F:
            r=m(torch.flip(t,f) if f else t); r=r['ink'] if isinstance(r,dict) else r; r=r[0] if isinstance(r,(list,tuple)) else r
            out=out+torch.sigmoid(torch.flip(r,[d-1 for d in f]) if f else r)
        if i%(bs*20)==0 and dev=='mps': torch.mps.empty_cache()
        for (y,x),z in zip(q,(out/len(F)).cpu().numpy()[:,0]): o[y:y+P,x:x+P]+=z*w; c[y:y+P,x:x+P]+=w
    return np.where(c>0,o/np.maximum(c,1e-6),0)
