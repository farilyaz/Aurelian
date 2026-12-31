# fetch only the tracks touching a z band from a public .vctracks store, into a sparse file: lfetch.py SCROLL Z0 Z1 OUT
import sys,json,os,re,numpy as np,urllib.request as u,time
from concurrent.futures import ThreadPoolExecutor as TP
s,z0,z1,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; B='https://dl.ash2txt.org/datasets/spiral_datasets/'
def g(x,r=None):
    for k in range(5):
        try: return u.urlopen(u.Request(x,headers={'User-Agent':'research-script/1.0',**({'Range':f'bytes={r[0]}-{r[1]}'} if r else {})}),timeout=120).read()
        except Exception as e: err=e; time.sleep(2*k+1)
    raise err
h=lambda x:[a for a in re.findall(r'href="([^"?]+)"',g(x).decode()) if not a.startswith(('/','..','http'))]
v=[a for a in h(B+s+'/') if a.endswith('/')][-1]; t=[a for a in h(B+s+'/'+v+'tracks/') if a.endswith('.vctracks/')][0]; U=B+s+'/'+v+'tracks/'+t; os.makedirs(out,exist_ok=True)
for f in ('metadata.json','family_codes.i8','offsets.i64','z_bounds.i32'):
    if not os.path.exists(out+'/'+f): open(out+'/'+f,'wb').write(g(U+f))
m=json.load(open(out+'/metadata.json')); n=m['point_count']; o=np.fromfile(out+'/offsets.i64','<i8'); zb=np.fromfile(out+'/z_bounds.i32','<i4').reshape(-1,2); print(m.get('track_count'),o.shape,zb.shape,zb.min(),zb.max())
hit=(zb[:,1]>=z0)&(zb[:,0]<=z1); b=4<<20; need=np.zeros(n*12//b+2,bool)
a=o[:-1][hit]*12//b; e=(o[1:][hit]*12-1)//b
for i,j in zip(a,e): need[i:j+1]=True
I=np.flatnonzero(need); print('tracks',hit.sum(),'blocks',len(I),'GB',len(I)*b/1e9,flush=True)
if '-n' in sys.argv: sys.exit()
p=out+'/coordinates.i32'; F=open(p,'r+b' if os.path.exists(p) else 'w+b'); F.truncate(n*12); d=F.fileno()
def f(i):
    lo=int(i)*b; hi=min(lo+b,n*12)-1
    if hi>=lo: x=g(U+'coordinates.i32',(lo,hi)); assert len(x)==hi-lo+1; os.pwrite(d,x,lo)
t0=time.time(); list(TP(8).map(f,I)); print('done',round(time.time()-t0),'s')
