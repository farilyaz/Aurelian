from up import *
X=np.load('ctl/w047_mesh.npy'); V=Vol('PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/'); Z,th,fl,q=upright(X,V.shape); print('control turned',th,'flipped',fl,q,Z.shape,X.shape)
import tifffile,glob
for d in sorted(glob.glob('m1203/*'))[::7]: X=np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'zyx'],-1); Z,th,fl,q=upright(X,(18977,6844,6844)); print(d[-9:],th,fl,q,Z.shape)
