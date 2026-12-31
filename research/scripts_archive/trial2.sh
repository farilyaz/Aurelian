set -e
export SSL_CERT_FILE=$(env/v/bin/python -m certifi); A=$HOME/.local/bin/aheno
$A run env/v/bin/python ftcrops.py run 2>&1 | grep -v aheno | tee ft2/prep.log
[ $(ls ft2/*_t.npy | wc -l) -eq 20 ] || { echo "PREP INCOMPLETE"; exit 1; }
$A run env/v/bin/python fttrain2.py 40000 ft2/faint2.pt > ft2/train.log 2>&1; tail -3 ft2/train.log
for k in 1447_0N 0306B_0; do $A run env/v/bin/python fttest2.py $k ft2/faint2.pt > ft2/test_$k.log 2>&1; grep -v aheno ft2/test_$k.log | tail -20; done; date
