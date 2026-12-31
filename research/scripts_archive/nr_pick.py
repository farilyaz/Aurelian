# fair test of the new reconstruction, step 1: 12 random windows on PHerc0139 traced sheets that hold writing in the sharp-scan map
import os,json,re,io,numpy as np,urllib.request as u
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; g=lambda x:u.urlopen(u.Request(B+x,headers={'User-Agent':'research-script/1.0'}),timeout=120).read()
D=[p.split('/')[-2] for p in re.findall(r'<Prefix>([^<]+)</Prefix>',g('?list-type=2&delimiter=/&prefix=PHerc0139/segments/').decode())[1:]]; rng=np.random.default_rng(139); os.makedirs('nr',exist_ok=True); L=[]
for d in rng.permutation([x for x in D if re.search(r'-w0\d\d_',x)]):
    if len(L)==12: break
    w=re.search(r'-(w0\d\d)_',d)[1]; j=f'p139/{w}.jpg'; b=d.split('-')[0]
    if not os.path.exists(j) or any(x[0]==w for x in L): continue
    try: X=np.stack([np.asarray(Image.open(io.BytesIO(g(f'PHerc0139/segments/{d}/mesh/{b}-on-20250728140407-9.362um.tifxyz/{c}.tif')))).astype('f4') for c in 'zyx'],-1)
    except Exception as e: print(w,'no mesh',e); continue
    ok=(X>0).all(-1); Xn=np.where(ok[...,None],X,np.nan); st=np.nanmedian(np.linalg.norm(np.diff(Xn,axis=1),axis=-1)); M=np.asarray(Image.open(j).convert('L')); H,W=ok.shape; print(w,X.shape,'step',round(float(st),1),'map',M.shape,'aspect',round(M.shape[1]/M.shape[0]/(W/H),3),flush=True)
    if not 17<st<23 or abs(M.shape[1]/M.shape[0]/(W/H)-1)>.03: continue
    m=np.asarray(Image.fromarray(M).resize((W,H),Image.BOX)); done=False
    for t in range(3000):
        r,c=rng.integers(0,max(H-70,1)),rng.integers(0,max(W-70,1)); o=ok[r:r+70,c:c+70]
        if o.shape==(70,70) and o.mean()>.97 and .06<(m[r:r+70,c:c+70]>110).mean()<.4: done=True; break
    if not done: print('  no window'); continue
    k=len(L); Y=np.zeros((160,190,3),'f4'); s=np.zeros((160,190),'i4'); Y[45:115,60:130]=X[r:r+70,c:c+70]; s[45:115,60:130]=o; np.savez_compressed(f'bg/z{k}.npz',X=Y,st=s,p=Y[80,95],conf=np.ones((160,190),'f4'),nw=s); np.save(f'nr/z{k}.npy',m[r:r+70,c:c+70]); L.append([w,int(r),int(c)])
json.dump(L,open('nr/list.json','w')); print(L)
