C8=PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/
C14=PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/
TOOL=front.py ROUNDS=100 env/v/bin/python bgrun.py gr/fresh3.json h 0,1,2,3,4,5,6,7,8,9,10,11
for i in 0 1 2 3 4 5 6 7 8 9 10 11; do [ $i = 11 ] && CT=$C14 || CT=$C8; env/v/bin/python -c "import numpy as np,sys;sys.exit(0 if (np.load('bg/h$i.npz')['st']>0).sum()>=50 else 1)" && ~/.local/bin/aheno run env/v/bin/python readpiece.py h$i $CT gr/fresh3.json $i; done
env/v/bin/python fresh3.py
