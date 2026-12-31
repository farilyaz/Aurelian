# cross-section along one line of a grown grid with both lines drawn: bgsec.py LIST PREFIX id r|c index from to -> bg/sec_*.png ; green = mine, magenta = reference
import json,sys,re,numpy as np
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw
import render as RR
from bundle import volume
from shard import SVol
L=json.load(open(sys.argv[1])); pre,i,ax,ix,a,b=sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]); s,v=L[i][3:5]
z=np.load(f'bg/{pre}{i}.npz'); G=z['X'].astype(float); S=np.load(f'bg/{pre}{i}_sd.npy'); m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); m/=np.linalg.norm(m,axis=-1,keepdims=True)+1e-9
t=(lambda A:A[ix,a:b]) if ax=='r' else (lambda A:A[a:b,ix]); g,sd,mm=t(G),t(S),t(m); n=len(g); u=np.arange(n)
fill=lambda A:np.stack([np.interp(u,u[np.isfinite(A[:,k])],A[np.isfinite(A[:,k]),k]) for k in range(3)],-1); g0=np.isfinite(g).all(-1); F=gaussian_filter1d(fill(g),4,axis=0); N=gaussian_filter1d(fill(mm),5,axis=0); N/=np.linalg.norm(N,axis=-1,keepdims=True)
mine=np.where(g0,((np.where(g0[:,None],g,F)-F)*N).sum(-1),np.nan); ref=mine-sd
K=8; uu=np.linspace(0,n-1,n*K); I=lambda A:np.stack([np.interp(uu,u,A[:,k]) for k in range(3)],-1); Fi,Ni=I(F),I(N); d=np.arange(-50,50.01,.25); P=Fi[None]+d[:,None,None]*Ni[None]
def ls(p):
    x=RR.get('?list-type=2&delimiter=/&prefix='+p) ; return re.findall(r'<Prefix>([^<]+)</Prefix>',x.decode())
R=[]
import urllib.request,ssl
x=urllib.request.urlopen(urllib.request.Request(f'https://{RR.H}/?list-type=2&delimiter=/&prefix={s}/volumes/{v}',headers={'User-Agent':'research-script/1.0'}),context=RR.CTX).read().decode(); ps=[p for p in re.findall(r'<Prefix>([^<]+)</Prefix>',x) if p.endswith('.zarr/')]; print(ps)
vc=[p for p in ps if 'vcd3d' in p]; vols=[volume(s,v)]+([SVol(vc[0],cap=1500)] if vc else [RR.Vol(ps[0])] if ps else [])
for V in vols:
    A=np.concatenate([V.sample(P[:,k:k+64]) for k in range(0,P.shape[1],64)],1); lo,hi=np.percentile(A,[2,99.5]); A=np.clip((A-lo)/(hi-lo+1e-6)*255,0,255).astype('u1'); im=Image.fromarray(A).convert('RGB'); R.append(im); im2=im.copy(); D=ImageDraw.Draw(im2)
    for q,col in((mine,(0,255,0)),(ref,(255,0,255))):
        for k in range(n-1):
            if np.isfinite(q[k]) and np.isfinite(q[k+1]): D.line([(k*K,(q[k]+50)*4),((k+1)*K,(q[k+1]+50)*4)],fill=col,width=2)
    R.append(im2)
W=Image.new('RGB',(R[0].width,sum(r.height+4 for r in R))); y=0
for r in R: W.paste(r,(0,y)); y+=r.height+4
W.save(f'bg/sec_{pre}{i}_{ax}{ix}.png')
