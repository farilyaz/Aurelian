import sys,numpy as np
from scipy.spatial import cKDTree
def norms(G):
    m=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); return m/(np.linalg.norm(m,axis=-1,keepdims=True)+1e-9)
def dist(G,sel,m,H,hs):  # signed distance of cells of G to grid H (upsampled 3x), nan where H does not pass over them
    U=[H[hs]]; 
    for a,b in((0,1),(1,0),(1,1)):
        A=H[:H.shape[0]-a,:H.shape[1]-b]; B=H[a:,b:]; k=np.isfinite(A).all(-1)&np.isfinite(B).all(-1); U+=[A[k]*2/3+B[k]/3,A[k]/3+B[k]*2/3]
    U=np.concatenate(U); d,j=cKDTree(U).query(G[sel],distance_upper_bound=60); ok=np.isfinite(d); V=np.full((len(d),3),np.nan); V[ok]=G[sel][ok]-U[j[ok]]; n=(V*m[sel]).sum(-1); lat=np.sqrt(np.maximum((V**2).sum(-1)-n**2,0)); n[~(lat<10)]=np.nan; return n
def votes(nm):
    z=np.load(f'bg/{nm}.npz'); G,st=z['X'].astype(float),z['st']; m=norms(G); sel=(st>0)&np.isfinite(m).all(-1); v=np.load(f'bg/{nm}_v.npz'); D=np.stack([dist(G,sel,m,H.astype(float),hs>0) for H,hs in zip(v['X'],v['st'])]); E=np.full((len(D),)+st.shape,np.nan); E[:,sel]=D; return st,E,v['seeds']
if __name__=='__main__':
    for nm in sys.argv[1:]:
        st,E,seeds=votes(nm); a=np.abs(np.load(f'bg/{nm}_sd.npy')); k=np.isfinite(a); cov=np.isfinite(E).sum(0); ag=(np.abs(E)<3).sum(0); fr=ag/np.maximum(cov,1); print('==',nm,'all %.3f %.3f'%((a[k]<3).mean(),(a[k]>8).mean()))
        for i,(s,e) in enumerate(zip(seeds,E)): q=np.isfinite(e); 
        print('  growth i: covers / agrees with piece:',[(int(np.isfinite(e).sum()),round(float((np.abs(e[np.isfinite(e)])<3).mean()),2)) for e in E])
        for c in range(0,6):
            q=k&(cov==c); 
            if q.sum()>50: print('  covered by',c,'n',q.sum(),'good %.3f'%(a[q]<3).mean())
        for lo,hi in((0,.01),(.01,.5),(.5,.75),(.75,.99),(.99,1.1)):
            q=k&(cov>=2)&(fr>=lo)&(fr<hi); 
            if q.sum(): print('  cov>=2 agree %.2f-%.2f n %d good %.3f off>8 %.3f'%(lo,hi,q.sum(),(a[q]<3).mean(),(a[q]>8).mean()))
