from up import *
import glob,tifffile,os,sys
M=np.load('reg/M.npy'); A=np.linalg.inv(M[:,:3]); V=Vol('PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr/',cap=300); V.z+='2/'; V.lvl=1
_one=V.one
def one(c):
    b=get(f'{V.z}{c[0]}/{c[1]}/{c[2]}'); return None if b is None else np.frombuffer(b,'u1').reshape(128,128,128)
V.one=one; J=[]
for d in glob.glob('m1203/*'):
    X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); Z,*q=upright(X,(18977,6844,6844)); F=(Z-M[:,3])@A.T; F[~((F>14)&(F<np.array([3785,6624,6624])-14)).all(-1)]=np.nan; ok=np.isfinite(F).all(-1)
    if ok.sum()*3.5e-4<.3: continue
    a=np.where(ok.any(1))[0]; b=np.where(ok.any(0))[0]; J.append((-ok.sum(),d.split('_')[-1],F[a[0]:a[-1]+1,b[0]:b[-1]+1]))
for n,k,F in sorted(J,key=lambda j:j[:2]):
    if os.path.exists(f'rs/{k}.ok'): continue
    t=time.time(); V.got=0; s=rend(V,F,f'rs/{k}.npy',half=10); open(f'rs/{k}.ok','w').close(); print(k,s,'cm2',round(-n*3.5e-4,1),'chunks',V.got,'s',round(time.time()-t),flush=True)
