import contextlib,io
from inkrun import *
torch.mps.set_per_process_memory_fraction(.4)
with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
print('params M',sum(p.numel() for p in m.parameters())/1e6); m.train(); o=torch.optim.AdamW(m.parameters(),1e-5)
for P,b in((128,2),(128,4),(256,1),(256,2)):
    try:
        for j in range(4):
            if j==1: t=time.time()
            x=torch.randn(b,1,17,P,P,device='mps'); r=m(x); r=r['ink'] if isinstance(r,dict) else r; r=r[0] if isinstance(r,(list,tuple)) else r; l=torch.nn.functional.binary_cross_entropy_with_logits(r,torch.zeros_like(r)); o.zero_grad(); l.backward(); o.step(); l.item()
        print(P,b,'s/step',round((time.time()-t)/3,2),'GB',round(torch.mps.driver_allocated_memory()/1e9,1),tuple(r.shape),flush=True)
    except RuntimeError as e: print(P,b,'failed',str(e)[:120],flush=True)
    torch.mps.empty_cache()
