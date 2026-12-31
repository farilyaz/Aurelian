export SSL_CERT_FILE=$(env/v/bin/python -m certifi)
while read -r a vid s ct o tr ink; do
  f=$(df -k . | tail -1 | awk '{print $4}'); [ "$f" -lt 4000000 ] && { echo "STOP low disk $f"; break; }
  $HOME/.local/bin/aheno run env/v/bin/python grow3.py "$a" 0 $vid $s < /dev/null 2>&1 | grep -v aheno | tail -1
  $HOME/.local/bin/aheno run env/v/bin/python growink.py gr/${o}_00.npz $ct $o < /dev/null 2>&1 | grep -v aheno | tail -2
  env/v/bin/python growread.py $o $tr $ink < /dev/null 2>&1 | tail -4; date
done < gr/run2.txt
