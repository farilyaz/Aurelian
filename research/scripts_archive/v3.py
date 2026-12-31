import sys,glob,numpy as np
from PIL import Image,ImageDraw
k=sys.argv[1]; ids=[int(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else None; R=[]
for fn in sorted(glob.glob(f's3/{k}_??.npz')):
    i=int(fn[-6:-4])
    if ids and i not in ids: continue
    d=np.load(fn); a=np.hstack([np.pad(x,((0,6),(0,6)),constant_values=128) for x in(d['f'],d['r'])]); im=Image.fromarray(a); s=.6 if ids else .42; im=im.resize((int(im.width*s),int(im.height*s)),Image.LANCZOS); ImageDraw.Draw(im).text((4,2),f'{k} sheet {i}: forward | backward',fill=255); R.append(np.asarray(im))
R+= [np.zeros_like(R[0])]*(len(R)%2); Image.fromarray(np.vstack([np.hstack(R[j:j+2]) for j in range(0,len(R),2)])).save('s3/v.png')
