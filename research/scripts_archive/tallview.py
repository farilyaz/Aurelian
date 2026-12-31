import json,os,numpy as np
from PIL import Image,ImageDraw
J=json.load(open('s4/joins.json')); L=[]; tot=0
def usable(k):
    from scipy.ndimage import map_coordinates
    S=np.load(f'st/{k}_sh.npy'); sv=np.load(f'st/{k[:-1]}_sv.npy').astype('f4'); mk=np.load(f'st/{k}_mask.npy'); D,h,w=sv.shape; Y,X=np.mgrid[:h,:w]; u=np.stack([map_coordinates(sv,[np.clip(s,0,D-1),Y,X],order=1)>60 for s in S])&mk; g=np.diff(S,axis=0)>=6; u[1:]&=g; u[:-1]&=g; return u
U={}
for sp,j in J.items():
    A=sp+'Ns'
    for a in sorted({int(x.split('_')[0]) for x in j}):
        parts=[(A,a,0,0)]+[(v[0],v[1],v[2]*8,v[3]*8) for x,v in j.items() if int(x.split('_')[0])==a]; parts=[p for p in parts if os.path.exists(f's4/{p[0]}_{p[1]:02d}.npz')]
        y0=min(p[2] for p in parts); H=max(p[2] for p in parts)-y0+1296; M={c:np.zeros((H,1500),'u1') for c in 'frgu'}
        for k,q,dy,dx in parts[::-1]:
            z=np.load(f's4/{k}_{q:02d}.npz'); 
            if k not in U: U[k]=usable(k)
            uu=np.kron(U[k][q],np.ones((8,8),'u1'))
            for c in 'frgu':
                t=(uu if c=='u' else z[c]); t=t[:1296,:1500]; o=M[c][dy-y0:dy-y0+t.shape[0],:t.shape[1]]; o[t>0]=t[t>0]
        cm=M['u'].sum()*((.000864 if sp[:5]=='0175A' else .0009362))**2; tot+=cm; np.savez_compressed(f's4/tall_{sp}_{a:02d}.npz',**M); L.append((sp,a,len(parts),cm,M)); print(sp,a,'parts',len(parts),'usable cm2 %.2f'%cm)
print('pieces',len(L),'cm2',round(tot,1)); w=325
for pg in range(0,len(L),9):
    O=Image.new('L',(2000,3*570))
    for i,(sp,a,n,cm,M) in enumerate(L[pg:pg+9]):
        for c in range(2):
            x=Image.fromarray(M['fr'[c]]); x=x.resize((w,int(x.size[1]*w/1500))); d=ImageDraw.Draw(x); d.text((3,3),f'{sp} sheet {a} '+('true' if c==0 else 'wrong')+f' {cm:.1f}cm2',fill=255); O.paste(x,((i%3)*668+c*330,i//3*570))
    O.save(f's4/tall{pg//9}.png')
