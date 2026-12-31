import numpy as np,sys
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
o,c=sys.argv[1:3]; z=np.load(f'gi/{o}.npz'); H,W=z['X'].shape[:2]; a=z[c]; s=z['start']; e=s&~binary_erosion(s); im=np.stack([a]*3,-1); E=np.kron(e,np.ones((20,20),bool))[:a.shape[0],:a.shape[1]]; im[:E.shape[0],:E.shape[1]][E]=(200,60,60)
I=Image.fromarray(im); I.thumbnail((1800,1800)); I.save(f'gi/{o}_view.png'); print(I.size,a.shape)
