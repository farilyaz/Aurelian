# contact sheets of one round: view.py ROUND -> gi/w2_KEY.png, each sheet forward|reversed, with share of area above 0.6
import numpy as np,glob,sys,os
from PIL import Image,ImageDraw
i=sys.argv[1]
for dn in sorted(glob.glob(f'w2/s4/*_{i}N.done')):
    k=os.path.basename(dn)[:-5]
    if k.startswith('1447'): continue
    fs=sorted(glob.glob(f'w2/s4/{k}s_*.npz')); T=[]
    for f in fs:
        d=np.load(f); ims=[]
        for s in 'fr':
            a=d[s]; ims.append(Image.fromarray(a).resize((a.shape[1]//4,a.shape[0]//4),Image.BOX))
        ok=d['f']>0
        T.append((f"{f[-6:-4]} f{(d['f']>153)[ok].mean() if ok.any() else 0:.3f} r{(d['r']>153)[ok].mean() if ok.any() else 0:.3f}",ims))
    if not T: print(k,'no sheets'); continue
    w,h=T[0][1][0].size; W,H=2*w+8,h+14; n=3
    S=Image.new('L',(n*W,H*((len(T)+n-1)//n)),70)
    for j,(t,(a,b)) in enumerate(T):
        x,y=j%n*W,j//n*H; S.paste(a,(x,y+13)); S.paste(b,(x+w+2,y+13)); ImageDraw.Draw(S).text((x+2,y+1),t,fill=255)
    S.save(f'gi/w2_{k}.png'); print(k,len(T),S.size)
