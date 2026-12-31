from reg1 import *
import random
s=9.612/9.362; t0=np.array([7936.,0,-32]); random.seed(3)
C5=np.load('reg/C5.npy',mmap_mode='r'); U=np.load('umb.npy')
VF=Vol(FZ,cap=60); VF.z=FZ; 
def fchunk(c): return np.frombuffer(get(f'{FZ}2/{c[0]}/{c[1]}/{c[2]}'),'u1').reshape(128,128,128).astype('f4')
VC=Vol(CZ,cap=60,n=16); P=[]; tries=[]
for zc in (2,8,14,20,26):
    for a in range(5):
        th=a*2*np.pi/5+zc; z=(zc+.5)*128*s+t0[0]; cy,cx=np.interp(z,U[:,0],U[:,1]),np.interp(z,U[:,0],U[:,2]); R=(700,1300)[a%2]; f=((np.array([z,cy+R*np.sin(th),cx+R*np.cos(th)])-t0)/s)//128; tries.append(tuple(int(v) for v in f))
def work(c):
    try: b=fchunk(c)
    except TypeError: return None
    if (b==0).mean()>.2: return None
    T=zoom(b[32:96,32:96,32:96],s,order=1); n=T.shape[0]; o=np.array(c)*128+32; p=s*(o+0.5*0)+t0; lo=np.round(p).astype(int)-40; S=np.zeros((n+80,)*3,'f4')
    for i in range(lo[0]//128,(lo[0]+n+79)//128+1):
        for j in range(lo[1]//128,(lo[1]+n+79)//128+1):
            for k in range(lo[2]//128,(lo[2]+n+79)//128+1):
                q0=get(f'{CZ}0/{i}/{j}/{k}')
                if q0 is None: continue
                q0=np.frombuffer(q0,'u1').reshape(128,128,128); w=np.array([i,j,k])*128; x=np.maximum(lo,w); y=np.minimum(lo+n+80,w+128); S[tuple(slice(a,b) for a,b in zip(x-lo,y-lo))]=q0[tuple(slice(a,b) for a,b in zip(x-w,y-w))]
    from scipy.signal import fftconvolve
    t=T-T.mean(); num=fftconvolve(S,t[::-1,::-1,::-1],'valid'); O=np.ones_like(T); m=fftconvolve(S,O,'valid')/T.size; v=fftconvolve(S**2,O,'valid')/T.size-m**2; cc=num/(T.size*T.std()*np.sqrt(np.maximum(v,1))); u=np.unravel_index(cc.argmax(),cc.shape); d=[]
    for a in range(3):
        if 0<u[a]<cc.shape[a]-1: i=list(u); i[a]-=1; l=cc[tuple(i)]; i[a]+=2; r=cc[tuple(i)]; e=cc[u]; d.append(u[a]+(l-r)/(2*(l-2*e+r)))
        else: d.append(u[a])
    c2=cc.copy(); c2[tuple(slice(max(0,x-6),x+7) for x in u)]=-1; return o,lo+np.array(d),float(cc.max()),float(c2.max())
t=time.time()
with ThreadPoolExecutor(4) as e: R=[r for r in e.map(work,tries) if r]
print(len(R),'blocks',round(time.time()-t),'s'); f=np.array([r[0] for r in R],float); c=np.array([r[1] for r in R]); q=np.array([r[2] for r in R]); q2=np.array([r[3] for r in R])
for a in range(len(R)): print(f[a].astype(int),np.round(c[a]-(s*f[a]+t0),1),'match',round(q[a],3),'next best',round(q2[a],3))
g=q-q2>.08; A=np.c_[f[g],np.ones(g.sum())]; M,*_=np.linalg.lstsq(A,c[g],rcond=None); e=np.linalg.norm(A@M-c[g],axis=1); k=e<=max(3*np.median(e),2); M,*_=np.linalg.lstsq(A[k],c[g][k],rcond=None); e=np.linalg.norm(A[k]@M-c[g][k],axis=1); loo=[]
for i in range(k.sum()): w=np.arange(k.sum())!=i; m,*_=np.linalg.lstsq(A[k][w],c[g][k][w],rcond=None); loo.append(np.linalg.norm(A[k][i]@m-c[g][k][i]))
print('used',k.sum(),'of',len(R),'residual voxels median',round(float(np.median(e)),2),'max',round(e.max(),2),'left-out median',round(float(np.median(loo)),2),'max',round(max(loo),2)); print(M.T.round(5)); np.save('reg/M.npy',M.T)
