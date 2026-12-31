import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
L=[('0175A_2',13,'f'),('0175B_3',10,'r'),('0175B_4',3,'f'),('0483A_3',12,'f'),('0800_3',7,'f'),('0490A_2',15,'f'),('1218_3',11,'f'),('1203_5',4,'f'),('1203_5',7,'f')]; W,H=480,416; out=[]
def usable(k):
    S=np.load(f'st/{k}s_sh.npy'); sv=np.load(f'st/{k}_sv.npy').astype('f4'); mk=np.load(f'st/{k}s_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]
    u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk; g=np.diff(S,axis=0)>=6; u[1:]&=g; u[:-1]&=g; return u
C=Image.new('RGB',(2*(2*W+16),5*(H+22)),(90,90,90)); D=ImageDraw.Draw(C)
for j,(p,i,s) in enumerate(L):
    k=p+'N'; d=np.load(f's4/{k}s_{i:02d}.npz'); a=d[s]; g=d['g']; u=usable(k)[i]; ok=a>0
    m=np.asarray(Image.fromarray(u.astype('u1')*255).resize((a.shape[1],a.shape[0]),0))>0
    um=8.64 if p[:4] in('0175','0483','0490','0800','1218','0268') else 9.362
    b=ok&(a>153); print(p,'sheet',i,'side',s,'usable %.2f'%u.mean(),'bright area on usable papyrus %.2f'%(m&b).sum().__truediv__(max(b.sum(),1)))
    rgb=np.stack([a]*3,-1).astype('f4'); rgb[~m]=rgb[~m]*[1,.45,.45]; gg=np.clip((g.astype('f4')-np.percentile(g[g>0],2))/(np.percentile(g[g>0],98)-np.percentile(g[g>0],2)+1e-6),0,1)*255; G=np.stack([gg]*3,-1)
    if s=='r': rgb,G=rgb[:,::-1],G[:,::-1]
    x0,y0=(j%2)*(2*W+16),(j//2)*(H+22)
    for v,q in enumerate((rgb,G)): C.paste(Image.fromarray(np.ascontiguousarray(q).astype('u1')).resize((W,H),Image.LANCZOS),(x0+v*(W+4),y0+18))
    D.text((x0+3,y0+3),f'{p} sheet {i} side {s}: ink map (red = badly traced) | papyrus',fill=(255,255,255)); mm=int(5000/um*W/a.shape[1]); D.line([x0+10,y0+H+8,x0+10+mm,y0+H+8],fill=(255,220,0),width=3); D.text((x0+14,y0+H-8),'5 mm',fill=(255,220,0))
C.save('s4/r3_shortlist.png')
