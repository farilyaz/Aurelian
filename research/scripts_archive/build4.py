# builder for the new search: build4.py SAMPLE... ; geometry -> surface prediction -> flatten -> snap -> raw stack; queue4/KEY when ready
import sys,json,os,re,subprocess,time,numpy as np
from up import *
R=np.load('st/C9_F.npy'); zs=np.sign(np.nanmedian(np.diff(R[...,0],axis=0))); os.makedirs('queue4',exist_ok=True); os.makedirs('s4',exist_ok=True); run=lambda *c: subprocess.run([sys.executable,*map(str,c)],check=True,stdout=subprocess.DEVNULL,stderr=open('build4.err','a'))
def one(s,i):
    J=json.load(open(f'seeds_{s}.json')); 
    if i>=len(J['seeds']): return
    k=f'{s[5:]}_{i}N'
    if os.path.exists(f's4/{k}.done') or os.path.exists(f'queue4/{k}'): return
    r=J['seeds'][i]; vid=re.search(r'/(\d{14})-',J['path']).group(1); n,t1,t2=[np.array(r[x]) for x in('n','t1','t2')]; t2=t2*zs*np.sign(t2[0] or 1); c=np.array(r['c']); a,b=np.meshgrid(np.arange(-32,33)*20.,np.arange(-37,38)*20.,indexing='ij'); mk=lambda g:c+a[...,None]*t2+g*b[...,None]*t1; F=mk(1)
    if np.nanmean(normals(F)[5:-5,5:-5]@n)<0: F=mk(-1)
    t=time.time(); np.save(f'st/{k}_F.npy',F); np.save(f'st/{k}_N.npy',np.broadcast_to(n/np.linalg.norm(n),F.shape).copy()); D,h,w=221,162,187; np.save(f'st/{k}_map.npy',np.zeros((D,h,w),'u1')); np.save(f'st/{k}_mask.npy',np.ones((h,w),bool))
    run('surfv.py',k,vid,s); run('flats.py',k); run('snap.py',k+'s'); n_=len(np.load(f'st/{k}s_sh.npy')); cov=np.load(f'st/{k}s_shc.npy'); print(k,n_,'sheets, mean coverage',round(float(cov.mean()),2),round(time.time()-t),'s',flush=True)
    if n_<3: open(f's4/{k}.done','w').close(); return
    run('autoN.py',s,i); open(f'queue4/{k}','w').close(); print(k,'ready',round(time.time()-t),'s',flush=True)
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    for s in sys.argv[3:]:
        while len(os.listdir('queue4'))>2: time.sleep(10)
        try:
            if not os.path.exists(f'seeds_{s}.json'): run('seeds.py',s,.35,.5,.65)
            one(s,i)
        except Exception as e: print('FAILED',s,i,repr(e)[:200],flush=True)
open('builder4.done','w').close()
