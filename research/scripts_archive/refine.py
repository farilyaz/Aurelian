# second stage: align every column with its neighbourhood by local cross-correlation. refine.py KEY OUTKEY [params]
import sys,time,numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
def refine(k,sched,verbose=1):
    M=np.load(f'st/{k}_map.npy').astype('f4'); u=np.load(f'st/{k}_fl.npy').astype('f4'); m=np.load(f'st/{k}_mask.npy'); D,h,w=u.shape; Z,Y,X=np.meshgrid(np.arange(D,dtype='f4'),np.arange(h,dtype='f4'),np.arange(w,dtype='f4'),indexing='ij'); u0=u; T=Z.copy(); t=time.time()
    for (mx,lat,ref,sz,sm) in sched:
        ok=((u>50)&m).astype('f4'); a=np.where(ok>0,u,90); a=a-gaussian_filter(a,(10,0,0)); a=gaussian_filter(a*ok,(.7,.6,.6)); W=gaussian_filter(ok,(0,ref,ref))+1e-3; R=gaussian_filter(a,(0,ref,ref))/W
        best=None; C=[]; ds=np.arange(-mx,mx+1); g=lambda x:gaussian_filter(x,(sz,lat,lat)); rr=g(R*R)+1e-3
        for d in ds:
            b=np.roll(a,-d,0); 
            if d>0: b[-d:]=0
            if d<0: b[:-d]=0
            C.append(g(b*R)/np.sqrt((g(b*b)+1)*rr))
        C=np.stack(C); i=C.argmax(0); pk=np.take_along_axis(C,i[None],0)[0]; c0=np.take_along_axis(C,np.clip(i-1,0,2*mx)[None],0)[0]; c1=np.take_along_axis(C,np.clip(i+1,0,2*mx)[None],0)[0]; sub=np.clip((c0-c1)/(2*(c0-2*pk+c1)-1e-6),-.5,.5)*((i>0)&(i<2*mx)); s=ds[i]+sub; wt=np.clip(pk,0,1)**4*m; s=gaussian_filter(s*wt,(sz*.7,sm,sm))/(gaussian_filter(wt,(sz*.7,sm,sm))+1e-4)
        T2=np.maximum.accumulate(Z+s+np.arange(D,dtype='f4')[:,None,None]*0,0); T=map_coordinates(T,[np.clip(T2,0,D-1),Y,X],order=1)+(T2-np.clip(T2,0,D-1)); u=map_coordinates(u0,[np.clip(T,0,D-1),Y,X],order=1)
        verbose and print('shift rms',round(float(np.sqrt((s[:,m]**2).mean())),2),'peak',round(float(pk[:,m].mean()),3),round(time.time()-t),'s',flush=True)
    return map_coordinates(M,[np.clip(T,0,D-1),Y,X],order=1)+(T-np.clip(T,0,D-1)),u,m
S={'e':[(4,1.5,8,3,2.5)]*3,'f':[(5,1.5,12,4,3),(4,1.2,8,3,2),(3,1,5,2.5,1.5),(3,1,4,2,1.2)],'g':[(6,1.5,5,4,2.5)]*4,'a':[(4,2,8,5,3)]*4,'b':[(6,3,14,7,4),(5,2,10,6,3),(4,2,8,5,2),(3,1.5,6,4,2)],'c':[(6,3,5,7,3)]*6,'d':[(6,3,30,8,5),(5,2,20,6,3),(4,2,12,5,2),(3,1.5,8,4,1.5)]}
if __name__=='__main__':
    k=sys.argv[1]
    for n in sys.argv[2]:
        M,u,m=refine(k,S[n],0); o=f'{k}r{n}'; np.save(f'st/{o}_map.npy',M); np.save(f'st/{o}_fl.npy',np.clip(u,0,255).astype('u1')); np.save(f'st/{o}_mask.npy',m)
        import shutil; [shutil.copy(f'st/{k}_{x}.npy',f'st/{o}_{x}.npy') for x in 'FN']
