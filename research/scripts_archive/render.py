import http.client,ssl,threading,time,json,sys,urllib.parse as q,numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from scipy.ndimage import map_coordinates,zoom
H='vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'; L=threading.local(); CTX=ssl.create_default_context()
def get(p):
    for k in range(6):
        try:
            if not getattr(L,'c',None): L.c=http.client.HTTPSConnection(H,timeout=40,context=CTX)
            L.c.request('GET','/'+q.quote(p),headers={'User-Agent':'research-script/1.0'}); r=L.c.getresponse(); b=r.read()
            if r.status==200: return b
            if r.status in(403,404): return None
        except Exception: pass
        L.c=None; time.sleep(.5*2**k)
    raise RuntimeError('fetch failed '+p)
class Vol:
    def __init__(s,z,cap=350,n=32): s.z=z; s.shape=json.loads(get(z+'0/.zarray'))['shape']; s.C=OrderedDict(); s.cap=cap; s.ex=ThreadPoolExecutor(n); s.got=0
    def one(s,c):
        b=get(f'{s.z}0/{c[0]}/{c[1]}/{c[2]}'); return None if b is None else np.frombuffer(b,'u1').reshape(128,128,128)
    def ensure(s,cs):
        m=[c for c in cs if c not in s.C]
        for c,a in zip(m,s.ex.map(s.one,m)): s.C[c]=a; s.got+=1
        for c in cs: s.C.move_to_end(c)
        while len(s.C)>max(s.cap,len(cs)): s.C.popitem(last=False)
    def sample(s,P):  # P (...,3) zyx
        lo=np.floor(P.reshape(-1,3).min(0)).astype(int); hi=np.floor(P.reshape(-1,3).max(0)).astype(int)+2; lo=np.maximum(lo,0)
        q0=np.floor(P.reshape(-1,3)).astype('i8'); e=lambda a:np.unique((a[:,0]>>7)*10**8+(a[:,1]>>7)*10**4+(a[:,2]>>7))
        k=np.unique(np.concatenate([e(q0+np.array(o)) for o in ((0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1))])); cs=[(int(a//10**8),int(a//10**4%10**4),int(a%10**4)) for a in k]; s.ensure(cs)
        B=np.zeros(hi-lo,'u1')
        for c in cs:
            a=s.C[c]
            if a is None: continue
            o=np.array(c)*128; x=np.maximum(lo,o); y=np.minimum(hi,o+128)
            if (y>x).all(): B[tuple(slice(i,j) for i,j in zip(x-lo,y-lo))]=a[tuple(slice(i,j) for i,j in zip(x-o,y-o))]
        return map_coordinates(B,np.moveaxis(P-lo,-1,0),order=1,output='f4')
def grid(X,y0,y1,x0,x1,up):  # upsample control grid by `up`, NaN outside
    r=(np.arange(y0,y1))/up; c=(np.arange(x0,x1))/up; R,Cc=np.meshgrid(r,c,indexing='ij'); o=np.stack([map_coordinates(X[...,k],[R,Cc],order=1,cval=np.nan) for k in range(3)],-1); return o
def normals(X):
    a=np.gradient(X,axis=0); b=np.gradient(X,axis=1); n=np.cross(a,b); return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)
def render(vol,X,half=12,up=20,tile=240,box=None,out=None,sign=1,budget=None):
    X=X.astype('f8').copy(); X[(X<=0).any(-1)]=np.nan; N=normals(X); H0,W0=X.shape[0]*up,X.shape[1]*up; y0,y1,x0,x1=box or(0,H0,0,W0)
    S=np.lib.format.open_memmap(out,'w+','u1',(2*half+1,y1-y0,x1-x0)) if out else np.zeros((2*half+1,y1-y0,x1-x0),'u1'); d=np.arange(-half,half+1)*sign; t=time.time()
    for n,i in enumerate(range(y0,y1,tile)):
        J=list(range(x0,x1,tile)); J=J if n%2==0 else J[::-1]
        for j in J:
            a,b=min(i+tile,y1),min(j+tile,x1); G=grid(X,i,a,j,b,up); ok=np.isfinite(G).all(-1); M=grid(N,i,a,j,b,up); ok&=np.isfinite(M).all(-1)
            if not ok.any(): continue
            p=G[ok]; m=M[ok]; m/=np.linalg.norm(m,axis=-1,keepdims=True); v=vol.sample(p[None]+d[:,None,None]*m[None]); T=np.zeros((len(d),)+ok.shape,'u1'); T[:,ok]=np.clip(np.rint(v),0,255); S[:,i-y0:a-y0,j-x0:b-x0]=T
    return S
