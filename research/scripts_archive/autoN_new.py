# build a stack around an automatically found patch: auto.py SAMPLE i
import sys,json,stacks as T
from stacks import *
s,i=sys.argv[1],int(sys.argv[2]); J=json.load(open(f'seeds_{s}.json')); r=J['seeds'][i]; key=f'{s[5:]}_{i}N'
zs=1.0; # direction sign once read from C9_F.npy (deleted in the clean-up); +1 rebuilds six saved frames exactly
n,t1,t2=[np.array(r[k]) for k in('n','t1','t2')]; t2=t2*zs*np.sign(t2[0] or 1); c=np.array(r['c'])
a,b=np.meshgrid(np.arange(-32,33)*20.,np.arange(-37,38)*20.,indexing='ij'); mk=lambda sg:c+a[...,None]*t2+sg*b[...,None]*t1
F=mk(1); 
if np.nanmean(normals(F)[5:-5,5:-5]@n)<0: F=mk(-1)
from recon import cube,shift
e=[x for x in json.load(open('gr/newct.json')) if x[0]==s][0]; assert e[2].rstrip('/')==J['path'].rstrip('/') or e[1] in J['path']
O=SVol(J['path'],lvl=0,cap=200,n=16); NV=SVol(e[3],lvl=0,cap=200,n=16); a0=cube(O,c,64); dz=(np.array(NV.shape)-np.array(O.shape))/2; g0,m0=max(((g+shift(a0,cube(NV,c+g,64))[0],shift(a0,cube(NV,c+g,64))[1]) for g in (np.zeros(3),dz.round())),key=lambda t:t[1])
rng=np.random.default_rng(0); nn=normals(F); u=np.argwhere(np.isfinite(nn[...,0])); Q=[];S=[];K=[]
for r0,c0 in u[rng.choice(len(u),20,replace=False)]:
    q=F[r0,c0]+rng.uniform(-90,90)*nn[r0,c0]; t,m=shift(cube(O,q,48),cube(NV,np.round(q)+g0,48)); Q.append(q);S.append(t+g0);K.append(m)
Q,S,K=map(np.array,(Q,S,K)); ok=K>.3; ok&=(abs(S-np.median(S[ok],0))<=6).all(1); assert ok.sum()>=8,'cannot line up'
zc=Q[ok][:,0].mean(); D=np.stack([np.ones(ok.sum()),Q[ok][:,0]-zc],1); L=np.linalg.lstsq(D,S[ok].astype(float),rcond=None)[0]; print(key,'lined up on',ok.sum(),'of 20 match',np.median(K[ok]).round(2),'shift',L[0].round(1),'left over',abs(S[ok]-D@L).max(0).round(2),flush=True)
class CV(SVol):
    def __init__(s_,_,**k): k['tag']=None; k['lvl']=0; k['cap']=900; super().__init__(e[3],**k)
    def sample(s_,P): P=np.asarray(P,float); P=P+L[0]+(P[...,:1]-zc)*L[1]; return super().sample(np.clip(P,1,np.array(s_.shape)-3))
T.SVol=CV; print(key,'score',r['score'],'n',np.round(n,2),flush=True); T.build(F,key,half=110)
