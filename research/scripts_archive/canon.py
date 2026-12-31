import sys,time,numpy as np,torch,torch.nn.functional as F
R='/private/tmp/claude-501/s/203288816094/scratchpad/scroll/'; sys.path.insert(0,R+'code/villa_main/ink-detection/optimized_inference')
def loadc(dev='mps'):
    from model_resnet3d_3d_decoder import RegressionModel
    m=RegressionModel(with_norm=True); s=torch.load(R+'model/canon_half.pt',map_location='cpu',weights_only=True,mmap=True); s={k:(v.float() if v.is_floating_point() else v) for k,v in s.items()}; r=m.load_state_dict(s,strict=False); print('missing',[k for k in r.missing_keys][:4],'unexpected',r.unexpected_keys[:4],flush=True); return m.eval().to(dev).half()
@torch.no_grad()
def inferc(m,v,start=None,rev=False,stride=128,bs=2,dev='mps',log=0,minv=.5):
    D,H,W=v.shape; s=D//2-31 if start is None else start; P=256; w=np.outer(np.hanning(P+2)[1:-1],np.hanning(P+2)[1:-1]).astype('f'); o=np.zeros((H,W),'f'); c=np.zeros((H,W),'f'); pos=[(y,x) for y in sorted(set(list(range(0,H-P,stride))+[H-P])) for x in sorted(set(list(range(0,W-P,stride))+[W-P])) if (v[D//2,y:y+P,x:x+P]>0).mean()>minv]; t=time.time()
    for i in range(0,len(pos),bs):
        q=pos[i:i+bs]; a=np.stack([v[s:s+62,y:y+P,x:x+P] for y,x in q]); a=a[:,::-1] if rev else a; x_=torch.from_numpy(np.minimum(a,200).astype('f4')/200)[:,None].to(dev).half(); p=F.interpolate(torch.sigmoid(m(x_).float()),scale_factor=4,mode='bilinear').cpu().numpy()[:,0]
        for (y,x),z in zip(q,p): o[y:y+P,x:x+P]+=z*w; c[y:y+P,x:x+P]+=w
        if log and i%log==0: print(i,len(pos),round(time.time()-t),flush=True)
    return np.where(c>0,o/np.maximum(c,1e-6),0)
