import json,glob,numpy as np
from bundle import volume
from refon import refon
VID={'PHerc0814':'20250804134230','PHerc0306B':'20250521133212','PHerc0211':'20250821151803','PHerc1447':'20250521151220'}
used={}
for tf,r,c,s,v in json.load(open('gr/trtests.json')): used.setdefault(tf,[]).append((r+31,c+36))
for ff in('gr/fresh.json','gr/fresh2.json'):
    for tf,r,c,s,v in json.load(open(ff)): used.setdefault(tf,[]).append((r+31,c+36))
for d in json.load(open('gr/places2.json')): used.setdefault(d['trace'],[]).append((d['r']+31,d['c']+36))
rng=np.random.default_rng(20261228); out=[]; skip={'w1447/w011.npy','w1447/w014.npy','w1447/w015.npy'}
F=[(s,f) for s in VID for f in sorted(glob.glob(f'dl_tr/{s}_*.npy'))]+[('PHerc1447',f) for f in sorted(glob.glob('w1447/w*.npy'))]
for s,f in F:
    if s=='PHerc1447' and f!='w1447/w013.npy': continue
    if f in skip: continue
    X=np.load(f); H,W=X.shape[:2]; V=volume(s,VID[s]); ok=np.isfinite(X).all(-1); P=[(y,x) for y in range(15,H-15,8) for x in range(15,W-15,8) if ok[y-5:y+6,x-5:x+6].all() and ok[max(y-45,0):y+46,max(x-45,0):x+46].sum()>=.6*91*91 and all(max(abs(y-a),abs(x-b))>=130 for a,b in used.get(f,[]))]; rng.shuffle(P); n=0; g=None
    for y,x in P[:6]:
        r,c=refon(X,V,y,x,45); n+=1
        if r>=.9: g=(int(y),int(x),round(r,3)); break
    print(s,f,X.shape[:2],'candidates',len(P),'tried',n,'->',g,flush=True)
    if g: out.append([f,g[0]-31,g[1]-36,s,VID[s],g[2]])
json.dump(out,open('gr/fresh3_pool.json','w')); print(len(out))
