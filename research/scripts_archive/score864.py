# published argus-v3 / ink9um / reader-v4 maps on 8.64um scans vs sharp-scan ink map of the same mesh. cut-off 110 as before. control: sharp map mirrored left-right.
import glob,os,sys,numpy as np
from PIL import Image
from scipy.stats import rankdata
Image.MAX_IMAGE_PIXELS=None
def auc(s,y):
    r=rankdata(s); n=y.sum(); return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 50<n<len(y)-50 else np.nan
rd=lambda f:Image.open(f)
for h in sorted(glob.glob('dl_864/*_hi.tif')):
    try:
        H=rd(h); W,Hh=H.size; k=8; w,g=W//k,Hh//k; hi=np.asarray(H.convert('L').resize((w,g),Image.BOX)).astype(float); o=[]
        for t in ('argus','ink9','rv4'):
            f=h.replace('_hi',f'_{t}')
            if not os.path.exists(f): o.append(f'{t} -'); continue
            L=rd(f); ar=(L.size[0]/L.size[1])/(W/Hh); lo=np.asarray(L.convert('L').resize((w,g),Image.BOX)).astype(float); ok=(hi>0)&(lo>0); y=hi>110; y2=y[:,::-1]; ok2=ok&(hi[:,::-1]>0)
            o.append(f'{t} {auc(lo[ok],y[ok]):.3f} (mirror {auc(lo[ok2],y2[ok2]):.3f}, bright {(lo[ok]>153).mean():.3f}, aspect {ar:.2f})')
        print(os.path.basename(h)[:-7],f'ink share {(hi>110)[hi>0].mean():.3f}',' | '.join(o),flush=True)
    except Exception as e: print(h,repr(e)[:100])
