from inkrun import *
import os
from scipy.ndimage import map_coordinates,gaussian_filter
os.makedirs('sw',exist_ok=True); k=sys.argv[1]; stp=int(sys.argv[2]) if len(sys.argv)>2 else 5
if __name__=='__main__': S=np.load(f'st/{k}.npy',mmap_mode='r'); Mp=np.load(f'st/{k}_map.npy',mmap_mode='r'); mk=np.load(f'st/{k}_mask.npy'); D,H,W=S.shape; h,w=mk.shape; q=8; hc,wc=h*q,w*q
def layers(lev,half=8,reg=None):
    a=gaussian_filter(np.asarray(Mp[lev]),.7); yy=(np.arange(hc)-3.5)/q; xx=(np.arange(wc)-3.5)/q; out=np.zeros((2*half+1,hc,wc),'u1')
    for i in range(0,hc,256):
        Y=np.arange(i,min(i+256,hc)); C=np.meshgrid(yy[max(i-1,0):Y[-1]+2],xx,indexing='ij'); f=map_coordinates(a,C,order=1,mode='nearest'); gy,gx=np.gradient(f); s=i-max(i-1,0); f,gy,gx=[t[s:s+len(Y)] for t in(f,gy,gx)]; n=1/np.sqrt(1+gy**2+gx**2); ok=np.repeat(np.repeat(mk[i//q:(Y[-1]//q)+1],q,0),q,1)[:len(Y)]&(f>half+1)&(f<D-half-2)
        if not ok.any(): continue
        z0=int(max(0,f[ok].min()-half-2)); z1=int(min(D,f[ok].max()+half+3)); y0=max(0,i-half-1); B=np.asarray(S[z0:z1,y0:Y[-1]+half+2,:wc]); yo,xo=np.nonzero(ok); o=np.arange(-half,half+1)[:,None]; fz,ny,nx=f[ok],-gy[ok]*n[ok],-gx[ok]*n[ok]; nz=n[ok]
        P=[fz+o*nz-z0,Y[yo]+o*ny-y0,xo+o*nx]; t=np.zeros((2*half+1,)+ok.shape,'u1'); t[:,ok]=map_coordinates(B,P,order=1,output='f4',mode='nearest'); out[:,i:i+len(Y)]=t
    return out
K=dict(P=256,stride=128,bs=2)
if __name__=='__main__':
    torch.mps.set_per_process_memory_fraction(.3); m=load(R+'dl_argus/argus-v2.pth'); R_=[]
    for n,l in enumerate(range(14,D-13,stp)):
        fn=f'sa/{k}_{l:03d}.npz'
        if os.path.exists(fn): continue
        torch.mps.empty_cache(); t=time.time(); v=layers(l); t1=time.time()-t; f=infer(m,v,start=0,**K); r=infer(m,v,start=0,rev=True,**K) if n%4==0 else None; ok=(v[8]>0)&(f>0); np.savez_compressed(fn,f=(np.clip(f,0,1)*255).astype('u1'),r=np.zeros(0) if r is None else (np.clip(r,0,1)*255).astype('u1'),g=v[6:11].mean(0).astype('u1')); print(l,'share>.6',round(float((f[ok]>.6).mean()),4),'back',None if r is None else round(float((r[ok]>.6).mean()),4),'p99.5',round(float(np.percentile(f[ok],99.5)),2),'s',round(t1),round(time.time()-t),flush=True)
