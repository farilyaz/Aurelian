CT=PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/
TOOL=front.py ROUNDS=100 env/v/bin/python bgrun.py gr/fresh2.json g 0,1,2,3,4,5,6
for i in 0 1 2 3 4 5 6; do env/v/bin/python -c "import numpy as np,sys;sys.exit(0 if (np.load('bg/g$i.npz')['st']>0).sum()>=50 else 1)" && ~/.local/bin/aheno run env/v/bin/python readpiece.py g$i $CT gr/fresh2.json $i; done
env/v/bin/python fresh2.py
