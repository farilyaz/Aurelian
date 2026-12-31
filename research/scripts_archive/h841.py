import io,json,os,numpy as np,tifffile,zlib
exec(open('ls.py').read().split('P=[(')[0].replace('def get(x)','def get0(x)').replace('=get(B','=get0(B'))
from scipy.stats import rankdata
def z3(p,lv):
    import numcodecs; m=json.loads(get0(B+p+f'{lv}/zarr.json')); sh=m['shape']; inn=512; big=m['chunk_grid']['configuration']['chunk_shape']; raw=get0(B+p+f'{lv}/c/0/0'); g=[c//inn for c in big]; n=g[0]*g[1]
    loc=m['codecs'][0]['configuration'].get('index_location','end'); L=n*16+4; ix=raw[-L:] if loc=='end' else raw[:L]; I=np.frombuffer(ix[:-4],'<u8').reshape(*g,2); out=np.zeros(big,'u1'); bl=numcodecs.Blosc()
    for i in range(g[0]):
        for j in range(g[1]):
            o,l=map(int,I[i,j])
            if o==2**64-1: continue
            out[i*inn:(i+1)*inn,j*inn:(j+1)*inn]=np.frombuffer(bl.decode(raw[o:o+l]),'u1').reshape(inn,inn)
    return out[:sh[0],:sh[1]]
for n,d in enumerate(ls('PHerc0841/segments/')[0]):
    L=d+'ink-labels/2.403um-volume-20260319124803/20260918/'
    P={}
    for k,_ in ls(d+'ink-detection/')[1]:
        nm=[t for t in('canon','ink9um','reader-v3','argus-v3','reader-v4') if t in k][0]; a=tifffile.imread(io.BytesIO(get0(B+k))); P[nm]=a; print(n,nm,a.shape,a.dtype,flush=True)
    try: P.update({x:np.squeeze(z3(L+x+'.zarr/',2)) for x in ('inklabels','supervision','validation')}); print({x:(P[x].shape,np.unique(P[x])[:6],round(float((P[x]>0).mean()),4)) for x in('inklabels','supervision','validation')})
    except Exception as e: print('label err',repr(e))
    np.savez_compressed(f'h841/{n}.npz',**P)
