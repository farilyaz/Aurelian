# ink-rich windows on published traces -> flattened stacks + the original detector's own full-strength map. ftcrops.py list | ftcrops.py run
import sys,json,re,os,numpy as np
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
A,B=100,140
if sys.argv[1]=='list':
    m=json.load(open('meta/all.json'))['samples']; want={'PHerc0814':8,'PHerc0009B':6,'PHerc0343P':3,'PHerc0211':2,'PHerc0306B':2}; O=[]; SZ={'PHerc0343P':(70,100),'PHerc0211':(70,100)}
    for s,n in want.items():
        C=[]
        for x in json.load(open('dl_tr/list.json')):
            if x['scroll']!=s: continue
            X=np.load(x['b']+'.npy'); o=np.isfinite(X).all(-1); H,W=o.shape; a,b=SZ.get(s,(A,B)); a,b=min(a,H),min(b,W); I=np.asarray(Image.open(x['b']+'.tif').convert('L').resize((W,H),Image.BOX)); k=(I>110)&o; S=lambda t:np.pad(t.astype('f8').cumsum(0).cumsum(1),((1,0),(1,0))); T,U=S(o),S(k)
            for r in range(0,H-a+1,5):
                for c in range(0,W-b+1,5):
                    f=lambda t:(t[r+a,c+b]-t[r,c+b]-t[r+a,c]+t[r,c])/(a*b)
                    if f(T)>.8: C.append((f(U),x['b'],r,c,a,b,np.nanmean(X[r:r+a,c:c+b],(0,1)).tolist(),x['vol']))
        C.sort(key=lambda z:-z[0]); g=[]
        for z in C:
            if len(g)==n: break
            if all((abs(z[2]-y[2])>=z[4] or abs(z[3]-y[3])>=z[5]) if z[1]==y[1] else np.linalg.norm(np.subtract(z[6],y[6]))>700 for y in g): g.append(z)
        for i,z in enumerate(g):
            v=re.search(r'/(\d{14})-',z[7]).group(1); p=sorted({o['path'] for x in m[s]['volumes'].values() for d in x['data'] for o in d.get('origins',[]) if v in o.get('path','') and '/volumes/' in o['path'] and 'vcd3d' in o['path']},key=len); O.append(dict(name=f'{s[5:]}_{i}',scroll=s,test=s=='PHerc0306B',b=z[1],r=z[2],c=z[3],h=z[4],w=z[5],ink=round(float(z[0]),3),vol=p[0] if p else z[7],vcd=bool(p))); print(O[-1])
    json.dump(O,open('ft2/crops.json','w'),indent=1)
else:
    import contextlib,io,time
    from inkrun import *
    import render as RR
    from shard import SVol
    torch.mps.set_per_process_memory_fraction(.3); K=dict(P=256,stride=128,bs=2,start=2)
    with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
    for q in json.load(open('ft2/crops.json')):
        n=q['name']
        if os.path.exists(f'ft2/{n}_t.npy'): continue
        t=time.time(); X=np.load(q['b']+'.npy').astype('f8'); H,W=X.shape[:2]; r,c,h,w=q['r'],q['c'],q['h'],q['w']; V=SVol(q['vol'],lvl=0,cap=700,n=32) if q['vcd'] else RR.Vol(q['vol'])
        vs=V.sample; lim=np.array(V.shape)-3; V.sample=lambda P: vs(np.clip(P,1,lim)); RR.render(V,X[r:r+h,c:c+w],half=10,up=20,out='ft2/tmp.npy',sign=-1); v=np.array(np.load('ft2/tmp.npy',mmap_mode='r')); os.remove('ft2/tmp.npy')
        I=Image.open(q['b']+'.tif').convert('L'); u,y=I.size[0]/W,I.size[1]/H; pub=np.asarray(I.crop((round(c*u),round(r*y),round((c+w)*u),round((r+h)*y))).resize((v.shape[2]//8,v.shape[1]//8),Image.BOX)).astype('f4'); po=lambda a:a[:pub.shape[0]*8,:pub.shape[1]*8].reshape(pub.shape[0],8,pub.shape[1],8).mean((1,3)); ok=po(v[10])>0
        f=infer(m,v,**K); torch.mps.empty_cache(); g=infer(m,v[::-1].copy(),**K); torch.mps.empty_cache(); cf,cg=[np.corrcoef(po(z)[ok],pub[ok])[0,1] for z in(f,g)]
        if cg>cf: v,f=v[::-1].copy(),g
        np.save(f'ft2/{n}_v.npy',v); np.save(f'ft2/{n}_pub.npy',pub); np.save(f'ft2/{n}_t.npy',f.astype('f2')); print(n,v.shape,'match to published map forward %.2f reversed %.2f'%(cf,cg),'ink share %.3f'%(f>.5).mean(),round(time.time()-t),'s',flush=True)
