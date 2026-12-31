import sys,numpy as np
from PIL import Image
for nm in sys.argv[1:]:
    d=np.load(f'gi/P_{nm}.npz'); f,pub,S=d['f'],d['pub'],d['S']; H,W=f.shape; s=max(1,round(W/1500)); rs=lambda a:np.asarray(Image.fromarray(a).resize((W//s,H//s),Image.BOX)); q=np.abs(S); m=np.zeros(S.shape+(3,),'u1'); m[np.isfinite(S)&(q<3)]=(40,120,40); m[np.isfinite(S)&(q>=3)]=(170,40,40); m=np.asarray(Image.fromarray(m).resize((W//s,H//s),0)); g=lambda a:np.repeat(rs(a)[...,None],3,2); F=np.clip(g(f).astype(int)+m//4,0,255).astype('u1'); Image.fromarray(np.vstack([F,np.full((8,W//s,3),255,'u1'),g(pub)])).save(f'gi/view_{nm}.png')
