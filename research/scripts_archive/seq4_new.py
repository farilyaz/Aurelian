# whole search, ONE heavy step at a time, each taking its turn through the Mac's guard (never kill or resume its paused jobs): seq4.py FROM TO SAMPLE... ; geometry -> surface prediction -> flatten -> snap -> raw stack; queue4/KEY when ready
import sys,json,os,re,subprocess,time,numpy as np
from up import *
zs=1.0; # direction sign once read from C9_F.npy (deleted in the clean-up); +1 rebuilds six saved frames exactly
os.makedirs('queue4',exist_ok=True); os.makedirs('s4',exist_ok=True); AH=os.path.expanduser('~/.local/bin/aheno'); run=lambda *c: subprocess.run([AH,'run',sys.executable,*map(str,c)],check=True,stdout=open('build4.log','a'),stderr=open('build4.err','a'))
def ink(k):
    subprocess.run([AH,'run',sys.executable,'ink3f.py',k+'s'],check=True,stdout=open('ink4.log','a'),stderr=subprocess.STDOUT); open(f's4/{k}.done','w').close(); os.path.exists(f'st/{k}.npy') and os.remove(f'st/{k}.npy'); print(k,'searched',flush=True)
def one(s,i):
    J=json.load(open(f'seeds_{s}.json')); 
    if i>=len(J['seeds']): return
    k=f'{s[5:]}_{i}N'
    if os.path.exists(f's4/{k}.done'): return
    if len([x for x in os.listdir('s4') if x.startswith(k+'s_')]) and os.path.exists(f'st/{k}.npy'): return ink(k)
    r=J['seeds'][i]; vid=re.search(r'/(\d{14})-',J['path']).group(1); n,t1,t2=[np.array(r[x]) for x in('n','t1','t2')]; t2=t2*zs*np.sign(t2[0] or 1); c=np.array(r['c']); a,b=np.meshgrid(np.arange(-32,33)*20.,np.arange(-37,38)*20.,indexing='ij'); mk=lambda g:c+a[...,None]*t2+g*b[...,None]*t1; F=mk(1)
    if np.nanmean(normals(F)[5:-5,5:-5]@n)<0: F=mk(-1)
    t=time.time(); np.save(f'st/{k}_F.npy',F); np.save(f'st/{k}_N.npy',np.broadcast_to(n/np.linalg.norm(n),F.shape).copy()); D,h,w=221,162,187; np.save(f'st/{k}_map.npy',np.zeros((D,h,w),'u1')); np.save(f'st/{k}_mask.npy',np.ones((h,w),bool))
    run('surfv.py',k,vid,s); run('flats.py',k); run('snap.py',k+'s'); n_=len(np.load(f'st/{k}s_sh.npy')); cov=np.load(f'st/{k}s_shc.npy'); print(k,n_,'sheets, mean coverage',round(float(cov.mean()),2),round(time.time()-t),'s',flush=True)
    if n_<3: open(f's4/{k}.done','w').close(); return
    run('autoN.py',s,i); print(k,'ready',round(time.time()-t),'s',flush=True); ink(k)
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    for s in sys.argv[3:]:
        try:
            if not os.path.exists(f'seeds_{s}.json'): run('seeds.py',s,.35,.5,.65)
            one(s,i)
        except Exception as e: print('FAILED',s,i,repr(e)[:200],flush=True)
open('seq4.done','w').close()
