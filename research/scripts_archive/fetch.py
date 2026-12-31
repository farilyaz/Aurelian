exec(open('ls.py').read().split('P=[(')[0])
import json,sys,numpy as np,time
# usage: fetch.py zarr_prefix y0 x0 size out
z,y0,x0,n,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
D,H,W=json.loads(get(B+q.quote(z+'0/.zarray')))['shape']; a=np.zeros((D,n,n),'u1'); t=time.time()
def g(c):
    i,j=c
    for k in range(4):
        try: b=np.frombuffer(get(B+q.quote(f'{z}0/0/{i}/{j}')),'u1').reshape(D,128,128); break
        except u.HTTPError as e:
            if e.code in(403,404): return 0
        except Exception: time.sleep(1)
    else: raise RuntimeError(c)
    Y,X=i*128-y0,j*128-x0; ys,xs=max(Y,0),max(X,0); ye,xe=min(Y+128,n),min(X+128,n); a[:,ys:ye,xs:xe]=b[:,ys-Y:ye-Y,xs-X:xe-X]; return 1
C=[(i,j) for i in range(y0//128,min(y0+n-1,H-1)//128+1) for j in range(x0//128,min(x0+n-1,W-1)//128+1)]
with ThreadPoolExecutor(24) as e: ok=sum(e.map(g,C))
np.save(out,a); print(out,a.shape,ok,'of',len(C),'chunks',round(time.time()-t),'s mean',a.mean(),'zero',(a==0).mean())
