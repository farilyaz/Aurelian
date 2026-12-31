from shard import *
import json,random,sys
from scipy.ndimage import gaussian_filter
m=json.load(open('meta/all.json'))['samples']; E='PHerc0125 PHerc0175A PHerc0175B PHerc0191 PHerc0257 PHerc0268 PHerc0483A PHerc0483B PHerc0490A PHerc0490B PHerc0800 PHerc0813 PHerc0826 PHerc1203 PHerc1218 PHerc1545'.split(); RD=['PHerc0139','PHerc1667','PHercParis4','PHerc0814']
def vols(s):
    for k,v in m[s]['volumes'].items():
        if (v['properties'].get('pixel_size_um') or 0)>7:
            for d in v['data']:
                if d['type']=='ome-zarr-vcd3d': yield k,v['properties'].get('pixel_size_um'),d['origins'][0]['path']
def stat(a):
    a=a.astype('f4'); ok=a>0
    if ok.mean()<.95: return None
    g=gaussian_filter(a,1); lo,md,hi=np.percentile(g,[5,50,95]); G=np.stack(np.gradient(gaussian_filter(a,1.2))); J=np.array([[gaussian_filter(G[i]*G[j],6)[16:48:8,16:48:8,16:48:8].mean() for j in range(3)] for i in range(3)]); w=np.linalg.eigvalsh(J); return lo/hi,(w[2]-w[1])/w.sum(),float((g<.6*hi).mean()),float(md)
def run(s):
    o=[]
    for k,px,p in list(vols(s))[:1]:
        V=SVol(p,n=16); random.seed(5); sh=np.array(V.shape)//64; R=[]; tr=0
        while len(R)<36 and tr<8:
            tr+=1; c=[]
            for _ in range(24): z=random.uniform(.25,.75); t=random.uniform(0,6.283); r=random.uniform(.08,.3); c.append((int(z*sh[0]),int((.5+r*np.sin(t))*sh[1]),int((.5+r*np.cos(t))*sh[2])))
            for a in V.ex.map(V.one,c):
                if a is not None and (q:=stat(a)): R.append(q)
        if R: R=np.array(R); return f"{s:12s} {k} {px} blocks {len(R):3d} gap/sheet {np.median(R[:,0]):.2f} layering {np.median(R[:,1]):.2f} gap share {np.median(R[:,2]):.2f} blocks with clear gaps {np.mean((R[:,0]<.6)):.2f} MB {V.bytes/1e6:.0f}",np.mean(R[:,0]<.6)*np.median(R[:,1])
        return f'{s} no data',0
    return f'{s} no compressed volume',0
for s in (sys.argv[1:] or RD+E):
    try: print(('READABLE ' if s in RD else '         ')+run(s)[0],flush=True)
    except Exception as e: print(s,type(e).__name__,str(e)[:100],flush=True)
