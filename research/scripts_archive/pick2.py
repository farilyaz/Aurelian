# candidate start patches whose SURROUNDINGS hold ink in the published map; no tool output is read here
import json,glob,re,os,numpy as np
from PIL import Image,ImageDraw; Image.MAX_IMAGE_PIXELS=None
from scipy.ndimage import uniform_filter
VID={'PHerc0814':'20250804134230','PHerc0306B':'20250521133212','PHerc0211':'20250821151803','PHerc0841':'20250821151531','PHerc1447':'20250521151220'}
L=[(x['scroll'],x['b']+'.npy',x['b']+'.tif') for x in json.load(open('dl_tr/list.json')) if x['scroll'] in VID]
for s,w,p in(('PHerc0841','w841','p841'),('PHerc1447','w1447','p1447')):
    for f in sorted(glob.glob(w+'/w*.npy')):
        for e in('jpg','png'):
            j=f'{p}/{f[-8:-4]}.{e}'
            if os.path.exists(j): L.append((s,f,j)); break
used={}
for tf,r,c,s,v in json.load(open('gr/trtests.json')): used.setdefault(tf,[]).append((r,c))
skip={'w1447/w011.npy','w1447/w014.npy','w1447/w015.npy'}   # tuning sheets
Q=[]
for s,f,j in L:
    if f in skip: continue
    X=np.load(f); o=np.isfinite(X).all(-1); H,W=o.shape
    if H<80 or W<90: continue
    I=np.asarray(Image.open(j).convert('L').resize((W,H),Image.BOX)).astype('f4'); k=(I>110)&o; S=lambda a:np.pad(a.astype('f8').cumsum(0).cumsum(1),((1,0),(1,0))); A,B=S(o),S(k); box=lambda T,a,b,c,d:T[b,d]-T[a,d]-T[b,c]+T[a,c]; C=[]
    for r in range(0,H-62,4):
        for c in range(0,W-72,4):
            if box(A,r,r+62,c,c+72)<.97*62*72 or any(abs(r-a)<87 and abs(c-b)<97 for a,b in used.get(f,[])): continue
            a,b,d,e=max(0,r-25),min(H,r+87),max(0,c-25),min(W,c+97); v=box(A,a,b,d,e)-box(A,r,r+62,c,c+72); q=box(B,a,b,d,e)-box(B,r,r+62,c,c+72)
            if v>=3500: C.append((q/v,r,c))
    C.sort(reverse=True); got=[]
    for q,r,c in C:
        if len(got)==2: break
        if all(abs(r-a)>=87 or abs(c-b)>=97 for _,a,b in got): got.append((q,r,c)); Q.append((float(q),s,f,j,int(r),int(c)))
Q.sort(reverse=True); out=[]
for q in Q:
    if sum(x[1]==q[1] for x in out)<6: out.append(q)
json.dump(out,open('gr/cand2.json','w')); T=[]
for n,(q,s,f,j,r,c) in enumerate(out):
    X=np.load(f); H,W=X.shape[:2]; I=Image.open(j).convert('L'); u,v=I.size[0]/W,I.size[1]/H; m=I.crop((int((c-25)*u),int((r-25)*v),int((c+97)*u),int((r+87)*v))).resize((610,560)).convert('RGB'); d=ImageDraw.Draw(m); d.rectangle((125,125,485,435),outline=(220,60,60)); d.text((4,4),f'{n} {s} {os.path.basename(f)[-18:-4]} {q:.2f}',fill=(255,255,0)); T.append(np.asarray(m)); print(n,s,f,r,c,round(q,3))
while len(T)%4: T.append(np.zeros_like(T[0]))
for p in range(0,len(T),12): Image.fromarray(np.vstack([np.hstack(T[i:i+4]) for i in range(p,min(p+12,len(T)),4)])).save(f'gr/cand2_{p//12}.png')
