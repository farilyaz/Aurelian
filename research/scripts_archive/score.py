# letter-sized (3 mm) window score, forward vs reversed; threshold = 99.9th pct of reversed windows of the same region
import sys,glob,numpy as np
from scipy.ndimage import uniform_filter,binary_erosion
def win(x,ok,s=312):
    a=uniform_filter(((x>153)&ok).astype('f4'),s)[s//2::78,s//2::78]; b=uniform_filter(ok.astype('f4'),s)[s//2::78,s//2::78]; return np.where(b>.8,a/np.maximum(b,.1),np.nan)
R={}
for k in sys.argv[1:]:
    F=[];B=[];lo=100 if k=='B1' else 40 if k.startswith('2') else 0
    for a in sorted(glob.glob(f'sa/{k}_[0-9]*.npz')):
        l=int(a[-7:-4])
        if l<lo: continue
        d=np.load(a); g=d['g']; ok=binary_erosion(uniform_filter((g>25).astype('f4'),41)>.5,iterations=20)
        f=win(d['f'],ok); F.append((l,f))
        if d['r'].size: B.append((l,win(d['r'],ok)))
    fb=np.concatenate([f[np.isfinite(f)] for l,f in F]); bb=np.concatenate([f[np.isfinite(f)] for l,f in B]); m={l for l,_ in B}; fm=np.concatenate([f[np.isfinite(f)] for l,f in F if l in m])
    print(f'{k}: depths {len(F)} windows {len(fb)} | same depths, share of windows above x: '+'  '.join(f'x={t}: fwd {np.mean(fm>t):.4f} back {np.mean(bb>t):.4f}' for t in(.03,.06,.1,.15)))
    c=sorted([(float(f[i]),l,int(i[0]*78+156),int(i[1]*78+156)) for l,f in F for i in map(tuple,np.argwhere(np.nan_to_num(f)>.05))],reverse=True); keep=[]
    for t in c:
        if all(abs(t[1]-u[1])>12 or abs(t[2]-u[2])+abs(t[3]-u[3])>400 for u in keep): keep.append(t)
    print('   top (score, depth, y, x):',[(round(a,3),*b) for a,*b in keep[:8]])
