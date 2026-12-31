# final trim of a grown piece: cut thin necks (erode by R cells, keep the part holding the start, grow back)
import numpy as np
from scipy.ndimage import binary_erosion,binary_dilation,binary_fill_holes,label,binary_closing
def trim(st,R=4):
    k=st>0; f=binary_closing(np.pad(k,8),iterations=2)[8:-8,8:-8]|k; e=binary_erosion(f,np.ones((3,3)),iterations=R); L,n=label(e); 
    if not n: return np.zeros_like(k)
    c=np.array(k.shape)//2; y,x=np.nonzero(L); j=((y-c[0])**2+(x-c[1])**2).argmin(); return binary_dilation(L==L[y[j],x[j]],np.ones((3,3)),iterations=R)&k
if __name__=='__main__':
    for i in(1,4,5,9):
        st=np.load(f'bg/e{i}.npz')['st']; S=np.load(f'bg/e{i}_sd.npy'); ron=np.load(f'bg/e{i}_edge.npz')['ron']; a=np.abs(S); k=np.isfinite(S)
        for R in(0,2,3,4,5,6,8):
            t=trim(st,R) if R else st>0; q=t&k; r=q&ron; print(i,'R',R,'area %.2f | all n %d %.3f off>8 %.3f | ref-on %.3f off>8 %.3f'%(t.sum()*(20*9.366e-4)**2,q.sum(),(a[q]<3).mean(),(a[q]>8).mean(),(a[r]<3).mean(),(a[r]>8).mean()))
