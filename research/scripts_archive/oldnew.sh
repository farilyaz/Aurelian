#!/bin/zsh
# held-out spots: raw stack once, old peel and new peel, same ink model on both
export SSL_CERT_FILE=$(env/v/bin/python -m certifi)
for i in 2 1; do k=0139_${i}H
 env/v/bin/python autoH.py PHerc0139 $i > st/$k.log 2>&1 || exit 1
 env/v/bin/python flatf.py $k > st/$k.flat.log 2>&1 || exit 1
 ln -sf $k.npy st/${k}s.npy
 env/v/bin/python sweep.py ${k}s 5 > sa/${k}s.log 2>&1 && touch sa/${k}s.done
 env/v/bin/python sweep.py $k 5 > sa/$k.log 2>&1 && touch sa/$k.done
 echo finished $k
done
