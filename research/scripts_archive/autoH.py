# build a stack around an automatically found patch: auto.py SAMPLE i
import sys,json,stacks as T
from stacks import *
s,i=sys.argv[1],int(sys.argv[2]); J=json.load(open(f'seeds_{s}H.json')); r=J['seeds'][i]; key=f'{s[5:]}_{i}H'
R=np.load('st/C9_F.npy'); zs=np.sign(np.nanmedian(np.diff(R[...,0],axis=0))); n,t1,t2=[np.array(r[k]) for k in('n','t1','t2')]; t2=t2*zs*np.sign(t2[0] or 1); c=np.array(r['c'])
a,b=np.meshgrid(np.arange(-32,33)*20.,np.arange(-37,38)*20.,indexing='ij'); mk=lambda sg:c+a[...,None]*t2+sg*b[...,None]*t1
F=mk(1); 
if np.nanmean(normals(F)[5:-5,5:-5]@n)<0: F=mk(-1)
class CV(SVol):
    def __init__(s_,_,**k): k['tag']=None; k['lvl']=0; k['cap']=900; super().__init__(J['path'],**k)
    def sample(s_,P): return super().sample(np.clip(P,1,np.array(s_.shape)-3))
T.SVol=CV; print(key,'score',r['score'],'n',np.round(n,2),flush=True); T.build(F,key,half=110)
