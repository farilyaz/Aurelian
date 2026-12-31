# render the same patch (same grid, same depths) from the 2.4 um scan: sharp1203.py KEY
import sys,stacks as T,shutil
from stacks import *
k=sys.argv[1]; M=np.load('reg/M.npy') if __import__('os').path.exists('reg/M.npy') else np.load('M.npy'); Ai=np.linalg.inv(M[:,:3]); b=M[:,3]; F=np.load(f'st/{k}_F.npy')
class CV(SVol):
    def __init__(s,z,**q): q['tag']=None; q['cap']=900; super().__init__(z,**q); s.real=np.array(s.shape); s.shape=[10**6]*3
    def sample(s,P): Q=(P-b)@Ai.T; return super().sample(np.clip(Q,1,s.real-3))
T.SVol=CV; print('fine z range',((F.reshape(-1,3)[np.isfinite(F).all(-1).ravel()]-b)@Ai.T)[:,0].min(),((F.reshape(-1,3)[np.isfinite(F).all(-1).ravel()]-b)@Ai.T)[:,0].max(),flush=True)
F0,N0=f'st/{k}_F.npy',f'st/{k}_N.npy'; T.build(F,'S'+k,half=110)
for x in('map','mask'): shutil.copy(f'st/{k}_{x}.npy',f'st/S{k}_{x}.npy')
