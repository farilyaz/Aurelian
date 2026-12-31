from render import *
import re
exec(open('ls.py').read().split('P=[(')[0].replace('def get(x)','def get0(x)').replace('=get(B','=get0(B'))
S='PHerc0139/segments/20260206000001-w047_2026020613/surface-volumes/'; D=ls(S)[0]; print([d.split('/')[-2] for d in D])
z=[d for d in D if '20260102150214' in d and 't2' not in d][0]; a=json.loads(get(z+'0/.zarray')); print(z.split('/')[-2],a['shape'],a['chunks'],a['compressor'],a.get('dimension_separator'))
sh,ch=a['shape'],a['chunks']; y0,x0,n=11230,15720,2304; o=np.zeros((sh[0],n,n),'u1'); t=time.time()
import numcodecs
cd=numcodecs.get_codec(a['compressor']) if a['compressor'] else None
def g(c):
    b=get(f"{z}0/{c[0]}{a.get('dimension_separator','.')}{c[1]}{a.get('dimension_separator','.')}{c[2]}")
    if b is None: return
    b=np.frombuffer(cd.decode(b) if cd else b,'u1').reshape(ch); Z,Y,X=c[0]*ch[0],c[1]*ch[1]-y0,c[2]*ch[2]-x0; ys,xs=max(Y,0),max(X,0); ye,xe=min(Y+ch[1],n),min(X+ch[2],n); ze=min(ch[0],sh[0]-Z); o[Z:Z+ze,ys:ye,xs:xe]=b[:ze,ys-Y:ye-Y,xs-X:xe-X]
C=[(k,i,j) for k in range(-(-sh[0]//ch[0])) for i in range(y0//ch[1],(y0+n-1)//ch[1]+1) for j in range(x0//ch[2],(x0+n-1)//ch[2]+1)]
with ThreadPoolExecutor(16) as e: list(e.map(g,C))
np.save('ctl/w047_24.npy',o); print(o.shape,len(C),'chunks',round(time.time()-t),'s',o.mean())
