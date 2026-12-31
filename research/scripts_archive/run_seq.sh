#!/bin/zsh
# wait for the two jobs already in progress, then: unseen-scroll test, then the search, one step at a time
cd /private/tmp/claude-501/s/203288816094/scratchpad/scroll; export SSL_CERT_FILE=$(env/v/bin/python -m certifi)
while kill -0 4370 2>/dev/null || kill -0 61871 2>/dev/null; do sleep 15; done
env/v/bin/python seq4.py 0 1 PHerc0813 PHerc0841 >> seq4.log 2>&1
rm -f seq4.done
exec env/v/bin/python seq4.py 0 4 PHerc1203 PHerc0826 PHerc0175A PHerc0813 PHerc0191 PHerc0800 PHerc1545 PHerc0125 PHerc0257 PHerc0483B PHerc0175B PHerc0483A PHerc0490A PHerc0490B PHerc1218 PHerc0268 >> seq4.log 2>&1
