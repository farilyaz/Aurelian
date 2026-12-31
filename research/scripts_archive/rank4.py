# rank peeled sheets by letter-like marks: rank4.py DIR KEYs. A mark counts only if letter-sized, stroke-thin, not a mark on the next sheets, and not lit when reversed.
import sys,glob,os,numpy as np
from scipy.ndimage import label,find_objects,distance_transform_edt,zoom
dr=sys.argv[1]; keys=sys.argv[2:] or sorted({os.path.basename(f)[:-7] for f in glob.glob(dr+'/*_[0-9][0-9].npz')}); out=[]; U=9.4/1000*2  # mm per px after /2
def marks(f,oth,r):
    L,n=label(f>140); K=[]
    for i,s in enumerate(find_objects(L),1):
        m=L[s]==i; h,w=[x*U for x in m.shape]; ar=m.sum()*U*U
        if not(1.0<max(h,w)<9 and min(h,w)>.4 and ar>.5): continue
        th=2*distance_transform_edt(np.pad(m,1)).max()*U
        rep=max([(o[s][m]>110).mean() for o in oth]+[0]); back=(r[s][m]>110).mean(); K.append((s[0].start*U+h/2,s[1].start*U+w/2,h,w,th,rep,back,ar/(h*w)))
    return K
for k in keys:
    fs=sorted(glob.glob(f'{dr}/{k}_[0-9][0-9].npz')); X=[np.load(f) for f in fs]; F=[x['f'][::2,::2] for x in X]; R=[x['r'][::2,::2] for x in X]
    for i in range(len(F)):
        oth=[F[j] for j in (i-2,i-1,i+1,i+2) if 0<=j<len(F)]; M=marks(F[i],oth,R[i]); good=[m for m in M if m[4]<1.3 and m[5]<.4 and m[6]<.3]; B=[m for m in marks(R[i],[R[j] for j in (i-2,i-1,i+1,i+2) if 0<=j<len(F)],F[i]) if m[4]<1.3 and m[5]<.4 and m[6]<.3]
        row=max([sum(abs(m[0]-g[0])<1.2 for m in good) for g in good]+[0]); out.append((row,len(good),len(B),len(M),k,i))
out.sort(reverse=True); print('best row | good marks | same count backwards | all marks | sheet'); [print(*o[:4],o[4],o[5]) for o in out[:25]]
print('totals per spot:'); [print(k,'forward',sum(o[1] for o in out if o[4]==k),'backward',sum(o[2] for o in out if o[4]==k),'sheets',sum(o[4]==k for o in out)) for k in keys]
