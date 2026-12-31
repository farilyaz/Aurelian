# Are neighbouring "sheets" of a spot really different surfaces? ink-map correlation / median gap in layers / share of area closer than 5 layers
import sys,glob,numpy as np
for k in sys.argv[1:]:
    X=[np.load(f) for f in sorted(glob.glob(f's4/{k}_[0-9][0-9].npz'))]; o=[]
    for i in range(len(X)-1):
        f,h=(X[j]['f'][::8,::8].astype(float) for j in (i,i+1)); m=(f>0)&(h>0)
        g=np.abs(X[i+1]['g'].astype(float)-X[i]['g'].astype(float)); g=g[np.isfinite(g)]
        o.append(f'{i}-{i+1}:{np.corrcoef(f[m],h[m])[0,1]:.2f}/{np.median(g):.0f}/{(g<5).mean():.2f}')
    print(k,' '.join(o))
