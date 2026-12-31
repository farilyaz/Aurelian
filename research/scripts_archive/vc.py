exec(open('ls.py').read().split('P=[(')[0])
z='PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/'
D,K=ls(z); print(D,K); 
for f in ('.zattrs','zarr.json','0/zarr.json','0/.zarray'):
    try: print(f,get(B+z+f).decode()[:900])
    except Exception as e: print(f,getattr(e,'code',e))
D,K=ls(z+'0/'); print(D[:3],K[:3])
if D: D2,K2=ls(D[len(D)//2]); print(D2[:3],K2[:3]); D3,K3=ls(D2[len(D2)//2]) if D2 else ([],K2); print(D3[:3],K3[len(K3)//2-2:len(K3)//2+3])
