from shard import *
z='PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked'; V=SVol(z+'-fast-q1-c64-v0.3.2.vcd3d.zarr/'); W=RR.Vol(z+'.zarr/'); print(V.S,V.c,'crc',V.crc,V.end); t=time.time()
for c in ((12,100,110),(30,80,70)):
    a=W.one(c); p=[(i,j,k) for i in(0,1) for j in(0,1) for k in(0,1)]; r=[V.one(tuple(2*x+y for x,y in zip(c,o))) for o in p]
    for o,b in zip(p,r): s=tuple(slice(64*i,64*i+64) for i in o); print(o,'none' if b is None else (b==a[s]).all(),end=' ')
    print('raw 2097 kB, compressed',V.bytes//1000,'kB')
