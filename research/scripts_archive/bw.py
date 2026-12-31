import sys; sys.path.insert(0,'.')
from render import *
import random
V=Vol('PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/')
random.seed(1)
for n in (16,48):
    V.ex=ThreadPoolExecutor(n); c=[(random.randint(50,70),random.randint(15,40),random.randint(15,40)) for _ in range(96)]; t=time.time(); V.ensure(list(dict.fromkeys(c))); s=time.time()-t; print(n,'threads',round(s,1),'s',round(len(c)*2.097/s,1),'MB/s')
