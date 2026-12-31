# cross-section of each scroll at its searched spot: dot = spot, line = direction the code calls OUTWARD
import json,sys,numpy as np
from shard import *
from PIL import Image,ImageDraw
T=[]
for s in sys.argv[1:]:
    J=json.load(open(f'seeds_{s}.json')); r=J['seeds'][0]; c=np.array(r['c']); n=np.array(r['n']); l=3; V=SVol(J['path'],lvl=l,n=16); E=V.c; f=2**l; z=int(c[0]/f); a=np.zeros(((V.shape[1]//E+1)*E,(V.shape[2]//E+1)*E),'u1'); cs=[(z//E,y,x) for y in range(-(-V.shape[1]//E)) for x in range(-(-V.shape[2]//E))]
    for q_,b in zip(cs,V.ex.map(V.one,cs)):
        if b is not None: a[q_[1]*E:(q_[1]+1)*E,q_[2]*E:(q_[2]+1)*E]=b[z%E]
    yy,xx=np.nonzero(a[::4,::4]>0); cy,cx=yy.mean()*4,xx.mean()*4; p=c[1:]/f; d=p-[cy,cx]; R=np.sqrt((a>0).sum()/np.pi); u=n[1:]/np.linalg.norm(n[1:])
    print(s,'spot distance from centroid / mean radius',round(float(np.hypot(*d)/R),2),'cos(outward, away from centroid)',round(float(u@d/np.hypot(*d)),2),'MB',V.bytes//10**6,flush=True)
    im=Image.fromarray(np.clip((a.astype(float)-60)*1.8,0,255).astype('u1')).convert('RGB'); dr=ImageDraw.Draw(im); y,x=p; dr.ellipse([x-9,y-9,x+9,y+9],fill=(255,60,60)); dr.line([x,y,x+u[1]*90,y+u[0]*90],fill=(255,220,0),width=5); dr.ellipse([cx-7,cy-7,cx+7,cy+7],fill=(60,220,255)); dr.text((5,5),s,fill=(255,255,255))
    k=640/max(im.size); im=im.resize((int(im.size[0]*k),int(im.size[1]*k))); o=Image.new('RGB',(640,640)); o.paste(im,(0,0)); T.append(o)
c_=4; rows=-(-len(T)//c_); O=Image.new('RGB',(640*c_,640*rows))
for i,t in enumerate(T): O.paste(t,(i%c_*640,i//c_*640))
O.thumbnail((2000,2000)); O.save('s4/where.png')
