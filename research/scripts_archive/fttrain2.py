# teach argus-v3 to give its full-strength answer when the ink is weakened. One run, last step used, PHerc1447 never touched.
import contextlib,io,glob,os,sys
from inkrun import *
from scipy.ndimage import gaussian_filter,label,binary_dilation
torch.mps.set_per_process_memory_fraction(.4); rng=np.random.default_rng(7); torch.manual_seed(7); P=128; N=int(sys.argv[1]); OUT=sys.argv[2]
F=sorted(glob.glob('ft/0841*_v.npy')+glob.glob('ft/0139*_v.npy')+[f for f in glob.glob('ft2/*_v.npy') if '0306B' not in f]); assert not any('1447' in f or '0306B' in f for f in F); SC=[os.path.basename(f).split('_')[0] for f in F]; V=[(np.load(f,mmap_mode='r'),np.load(f.replace('_v.npy','_t.npy')).astype('f4')) for f in F]
idx=[]; clean=[]
for n,(v,t) in enumerate(V):
    for y in range(0,t.shape[0]-P+1,32):
        for x in range(0,t.shape[1]-P+1,32):
            if (v[10,y:y+P:4,x:x+P:4]>0).mean()<.97: continue
            c=t[y:y+P,x:x+P]; (idx if (c>.5).mean()>.03 else clean).append((n,y,x))
print('sheets',len(V),'patches with ink',len(idx),'clean',len(clean),flush=True); byn={}; I2={}; C2={}
for z in idx: I2.setdefault(SC[z[0]],[]).append(z)
for z in clean: C2.setdefault(SC[z[0]],[]).append(z)
KS=sorted(I2); KC=sorted(C2); print({s:(len(I2.get(s,[])),len(C2.get(s,[]))) for s in sorted(set(SC))},flush=True)
for n,y,x in idx+clean: byn.setdefault(n,[]).append((y,x))
lm=lambda a:np.stack([gaussian_filter(z,12) for z in a])
def mix(v,d,a,s): mv,md=lm(v),lm(d); return v*(1-a)+(s*mv+(1-s)*md+s*(v-mv)+np.sqrt(1-s*s)*(d-md))*a
def item():
    q=I2[KS[rng.integers(len(KS))]] if rng.random()<.7 or not KC else C2[KC[rng.integers(len(KC))]]; n,y,x=q[rng.integers(len(q))]
    y=min(max(y+rng.integers(-16,17),0),V[n][1].shape[0]-P); x=min(max(x+rng.integers(-16,17),0),V[n][1].shape[1]-P); st=rng.integers(1,4); g=lambda y,x:V[n][0][st:st+17,y:y+P,x:x+P].astype('f4'); v=g(y,x); t=V[n][1][y:y+P,x:x+P].copy()
    if rng.random()<.5:
        s=0. if rng.random()<.15 else rng.uniform(.25,.95); mask=[]; ink=binary_dilation(t>.4,iterations=10); L,c=label(ink)
        for l in range(1,c+1): mask.append((L==l,True))
        # the same edit on clean papyrus, so the edit itself never means ink
        n2,y2,x2=idx[rng.integers(len(idx))]; sh=binary_dilation(V[n2][1][y2:y2+P,x2:x2+P]>.4,iterations=10)[::-1,::-1]&~binary_dilation(ink,iterations=8)
        if sh.sum()>300: mask.append((sh,False))
        d=v.copy(); A=np.zeros((P,P),'f4')
        for M,isink in mask:
            for _ in range(25):
                yy,xx=byn[n][rng.integers(len(byn[n]))]
                if (V[n][1][yy:yy+P,xx:xx+P][M]<.2).all(): d[:,M]=g(yy,xx)[:,M]; A[M]=1; break
            else: continue
            if s==0 and isink: t[M]=np.minimum(t[M],.02)
        v=mix(v,d,gaussian_filter(A,4),s)
    if rng.random()<.3: v=v+rng.normal(0,rng.uniform(0,.7)*v[8].std(),v.shape)
    v=np.clip(v,0,255).astype('u1')
    if rng.random()<.5: v,t=v[:,::-1],t[::-1]
    if rng.random()<.5: v,t=v[:,:,::-1],t[:,::-1]
    return norm(np.ascontiguousarray(v)),np.ascontiguousarray(t)
with contextlib.redirect_stdout(io.StringIO()): m=load(R+'dl_argus3/argus-v3.pth')
o=torch.optim.AdamW(m.parameters(),2e-5,weight_decay=1e-4); L=[]; t0=time.time()
for j in range(1,N+1):
    for gr in o.param_groups: gr['lr']=2e-5*min(1,j/200)*(.5+.5*np.cos(np.pi*j/N))
    b=[item() for _ in range(2)]; x=torch.from_numpy(np.stack([z[0] for z in b])[:,None]).float().to('mps'); y=torch.from_numpy(np.stack([z[1] for z in b])[:,None]).float().to('mps')
    r=m(x); r=r['ink'] if isinstance(r,dict) else r; r=r[0] if isinstance(r,(list,tuple)) else r; l=torch.nn.functional.binary_cross_entropy_with_logits(r,y,weight=1+2*y); o.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); L.append(l.item())
    if j%250==0: print(j,'loss',round(float(np.mean(L[-250:])),4),'min',round((time.time()-t0)/60,1),flush=True); torch.mps.empty_cache()
    if j%2000==0 or j==N: torch.save(m.state_dict(),OUT+'.tmp'); os.replace(OUT+'.tmp',OUT)
