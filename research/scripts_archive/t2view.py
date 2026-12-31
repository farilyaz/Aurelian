import numpy as np,glob
from PIL import Image,ImageDraw
def pool(a,q=8): h,w=a.shape[0]//q,a.shape[1]//q; return a[:h*q,:w*q].reshape(h,q,w,q).mean((1,3))
def found(P,p,n): c=np.quantile(P[n],.98); return (P[p]>c).mean(),c
for k in('1447_0Ns','0306B_0'):
    A={};
    for f in sorted(glob.glob(f'ft2/test_{k}_*.npz')):
        d=np.load(f); p,n=d['pos'],d['neg']; rows=[]
        for s in(100,60):
            for m in('old','new'):
                P=pool(d[f'{m}_{s}'].astype('f4'))[:p.shape[0],:p.shape[1]]; A.setdefault((m,s),[]).append((P[p],P[n])); rows.append(P)
        print(f,'per sheet 60%%: old %.3f new %.3f | 100%%: old %.3f new %.3f'%(found(rows[2],p,n)[0],found(rows[3],p,n)[0],found(rows[0],p,n)[0],found(rows[1],p,n)[0]))
        ims=[]
        for key in('old_100','old_60','new_60'):
            P=pool(d[key].astype('f4'),4); hi=np.percentile(P[P>0],99.5); lo=np.percentile(P[P>0],50); ims.append(Image.fromarray((np.clip((P-lo)/(hi-lo),0,1)*255).astype('u1')))
        w,h=ims[0].size; C=Image.new('L',(w*3+20,h+18),128); D=ImageDraw.Draw(C)
        for i,(im,t) in enumerate(zip(ims,('original, full strength','original, 60%','retrained, 60%'))): C.paste(im,(i*(w+10),18)); D.text((i*(w+10)+4,3),t,fill=255)
        C.save(f.replace('.npz','_view.png')); print(C.size)
    for (m,s),L in A.items():
        a=np.concatenate([x[0] for x in L]); b=np.concatenate([x[1] for x in L]); print(k,m,s,'found %.4f'%(a>np.quantile(b,.98)).mean())
