import numpy as np,contextlib,io,os
from inkrun import *
import sweep as W
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
torch.mps.set_per_process_memory_fraction(.3); K=dict(P=256,stride=128,bs=2); k='1545_1Ns'; W.q=8; W.Mp=np.load(f'st/{k}_sh.npy'); W.S=np.load('st/1545_1N.npy',mmap_mode='r'); W.mk=np.load(f'st/{k}_mask.npy'); W.D,W.H,W.W=W.S.shape; W.h,W.w=W.mk.shape; W.hc,W.wc=W.h*8,W.w*8; O={}
for nm,ck in(('argus','dl_argus3/argus-v3.pth'),('rv4','dl_r4/reader-v4.pth')):
    with contextlib.redirect_stdout(io.StringIO()): m=load(R+ck)
    for i in (2,4):
        v=W.layers(i,half=10)
        for tag,kw in (('f',dict(start=2)),('r',dict(start=2,rev=True)),('m2',dict(start=0)),('p2',dict(start=4))):
            if nm=='rv4' and tag in('m2','p2'): continue
            O[f'{nm}_{i}_{tag}']=infer(m,v,**kw,**K); torch.mps.empty_cache()
    del m
np.savez_compressed('s4/f4test.npz',**O)
