import numpy as np,json,re,render as RR
L=json.load(open('dl_tr/list.json')); m=json.load(open('meta/all.json'))['samples']; rng=np.random.default_rng(5); T=[]; want={'PHerc0814':4,'PHerc0306B':1,'PHerc0211':1,'PHerc0841':2,'PHerc1447':2}
import glob
L+=[dict(b=f[:-4],scroll='PHerc0841',vol='x/20250821151531-') for f in sorted(glob.glob('w841/w*.npy'))]+[dict(b=f[:-4],scroll='PHerc1447',vol='x/20250521151220-') for f in sorted(glob.glob('w1447/w*.npy')) if f[-8:-4] not in('w011','w014','w015','w016','w017')]
for s,n in want.items():
    A=[x for x in L if x['scroll']==s]; vid=re.search(r'/(\d{14})-',A[0]['vol']).group(1); p=f'{s}/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json'; ok=RR.get(p) is not None; print(s,vid,'surface prediction',ok)
    if not ok: continue
    o=rng.permutation(len(A)); g=0
    for q in o:
        if g==n: break
        X=np.load(A[q]['b']+'.npy'); f=np.isfinite(X).all(-1); H,W=f.shape
        if H<80 or W<90 : print('  small',A[q]['b'],f.shape); continue
        for _ in range(2000):
            r,c=rng.integers(0,H-62),rng.integers(0,W-72); a,b=max(0,r-25),max(0,c-25)
            if f[r:r+62,c:c+72].mean()>.97 and f[a:r+87,b:c+97].sum()>62*72+3500: T.append((A[q]['b']+'.npy',int(r),int(c),s,vid)); g+=1; break
        else: print('  no room',A[q]['b'])
json.dump(T,open('gr/trtests.json','w')); [print(t) for t in T]
