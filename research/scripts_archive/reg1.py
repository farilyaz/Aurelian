from up import *
import os
from scipy.ndimage import rotate
def whole(z,l,n=24):
    s=json.loads(get(f'{z}{l}/.zarray'))['shape']; a=np.zeros(s,'u1')
    def g(c):
        b=get(f'{z}{l}/{c[0]}/{c[1]}/{c[2]}')
        if b: i=[slice(k*128,min(k*128+128,e)) for k,e in zip(c,s)]; a[tuple(i)]=np.frombuffer(b,'u1').reshape(128,128,128)[tuple(slice(0,x.stop-x.start) for x in i)]
    with ThreadPoolExecutor(n) as e: list(e.map(g,[(i,j,k) for i in range(-(-s[0]//128)) for j in range(-(-s[1]//128)) for k in range(-(-s[2]//128))]))
    return a
CZ='PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/'; FZ='PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr/'
if __name__=='__main__':
    t=time.time()
    for n,z in (('C5',CZ),('F5',FZ)):
        if not os.path.exists(f'reg/{n}.npy'): np.save(f'reg/{n}.npy',whole(z,5)); print(n,np.load(f'reg/{n}.npy',mmap_mode='r').shape,round(time.time()-t),flush=True)
    C=np.load('reg/C5.npy').astype('f4'); F=np.load('reg/F5.npy')
    z=zoom(F[:F.shape[0]//4*4,:F.shape[1]//4*4,:F.shape[2]//4*4].astype('f4').reshape(F.shape[0]//4,4,F.shape[1]//4,4,F.shape[2]//4,4).mean((1,3,5)),307.584/299.584,order=1); np.save('reg/f300.npy',z); print('pooled',z.shape)
    N=256; pad=lambda a:np.pad(a,[(0,N-a.shape[0]),(0,N-a.shape[1])]); nz=lambda a:(a-a.mean())/(a.std()+1e-6)
    FC=np.fft.rfft2(np.stack([pad(nz(s)) for s in C])); best=[]
    for i in (z.shape[0]//4,z.shape[0]//2,3*z.shape[0]//4):
        r=[]
        for fl in (0,1):
            for th in range(0,360,4):
                a=rotate(z[i][:,::-1] if fl else z[i],th,reshape=False,order=1); f=np.conj(np.fft.rfft2(pad(nz(a))))
                p=np.fft.irfft2(FC*f)/(a.size); m=p.reshape(len(C),-1); k=m.max(1); j=int(k.argmax()); u=int(m[j].argmax()); dy,dx=u//N,u%N; r.append((round(float(k[j]),3),'flip' if fl else 'same',th,j,dy-N*(dy>N//2),dx-N*(dx>N//2)))
        r.sort(reverse=True); print('fine slice',i,r[:4],'runner-up elsewhere',next((x for x in r if abs(x[3]-r[0][3])>8 or min(abs(x[2]-r[0][2]),360-abs(x[2]-r[0][2]))>12),None),flush=True)
