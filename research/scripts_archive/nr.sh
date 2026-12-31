V=PHerc0139/volumes; O=$V/20250728140407-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/; N=$V/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/
for k in 0 1 2 3 4 5 6 7 8 9 10 11; do
 ~/.local/bin/aheno run env/v/bin/python recon.py z$k $O $N && for x in "z$k $O" "z${k}n $N"; do set -- $x; [ -e gi/P_$1.npz ] || ~/.local/bin/aheno run env/v/bin/python readpiece.py $1 $2 </dev/null; done
done
env/v/bin/python nr_score.py
