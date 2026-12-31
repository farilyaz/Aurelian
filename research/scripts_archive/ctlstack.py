import stacks as T, shard, io, tifffile, json, sys, re
from stacks import *
exec(open('ls.py').read().split('P=[(')[0].replace('def get(x)','def get0(x)').replace('=get(B','=get0(B'))
from render import get
S='PHerc0139/segments/20260206000001-w047_2026020613/mesh/'; D=[d for d in ls(S)[0]]; print([d.split('/')[-2] for d in D]); d=[x for x in D if '20260102150214' in x and 't2' not in x][0]
X=np.stack([tifffile.imread(io.BytesIO(get(d+c+'.tif'))) for c in 'zyx'],-1).astype('f8'); print(X.shape,json.loads(get(d+'meta.json')).get('scale')); X[(X<=0).any(-1)]=np.nan
z='PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/'; V=SVol(z,lvl=2); print('vol',V.shape)
F=(X-1.5)/4; st=np.nanmedian(np.linalg.norm(np.diff(F,axis=1),axis=-1)); print('grid step in level-2 voxels',st)
from scipy.ndimage import zoom as zm
f=st/20; H,W=X.shape[:2]; cy,cx=int((1536+1280)/5840*H),int((2944+1280)/8440*W); hy,hx=int(50/f),int(56/f); sub=F[cy-hy:cy+hy,cx-hx:cx+hx]; G=np.stack([map_coordinates(sub[...,i],np.meshgrid(np.arange(0,sub.shape[0]-1,1/f),np.arange(0,sub.shape[1]-1,1/f),indexing='ij'),order=1,cval=np.nan) for i in range(3)],-1); print('window',G.shape,np.isfinite(G).all(-1).mean(),'step',np.nanmedian(np.linalg.norm(np.diff(G,axis=1),axis=-1)))
class CV(SVol):
    def __init__(s,_,**k): k['tag']='C2'; super().__init__(z,**k)
T.SVol=CV; T.build(G,'C1',half=60)
