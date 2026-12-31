import sys; sys.path.insert(0,'.')
from render import *
exec(open('ls.py').read().split('P=[(')[0].replace('def get(x)','def get0(x)').replace('=get(B','=get0(B'))
import tifffile,io
S='PHerc0139/segments/20260206000001-w047_2026020613/mesh/'; D=[d for d in ls(S)[0] if '20250728140407' in d]; print(D)
D=[d for d in D if 't2' not in d]; print(get(D[0]+'meta.json').decode()[:900])
X=np.stack([tifffile.imread(io.BytesIO(get(D[0]+c+'.tif'))) for c in 'zyx'],-1); print('grid',X.shape,'x20',X.shape[0]*20,X.shape[1]*20,'valid',(X>0).all(-1).mean()); np.save('ctl/w047_mesh.npy',X)
V=Vol('PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/'); t=time.time(); A=render(V,X,box=(2400,2880,3600,4080)); print('chunks',V.got,'sec',round(time.time()-t,1))
R=np.load('ctl/w047.npy',mmap_mode='r')[:,2400-1536:2880-1536,3600-2944:4080-2944].astype('f'); A=A.astype('f')
for nm,Q in (('same',A),('reversed',A[::-1])):
    c=[(round(float(np.corrcoef(Q[12,::2,::2].ravel(),R[k,::2,::2].ravel())[0,1]),3),k) for k in range(28)]; print(nm,'best layer match',max(c))
