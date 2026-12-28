import http.client, ssl, threading, time, json, urllib.parse as q, numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from scipy.ndimage import map_coordinates

__all__ = [
    "map_coordinates",
    "OrderedDict",
    "ThreadPoolExecutor",
    "Vol",
    "get",
    "H",
    "L",
    "CTX",
]
H = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
L = threading.local()
CTX = ssl.create_default_context()


def get(p):
    for k in range(6):
        try:
            if not getattr(L, "c", None):
                L.c = http.client.HTTPSConnection(H, timeout=40, context=CTX)
            L.c.request(
                "GET", "/" + q.quote(p), headers={"User-Agent": "research-script/1.0"}
            )
            r = L.c.getresponse()
            b = r.read()
            if r.status == 200:
                return b
            if r.status in (403, 404):
                return None
        except Exception:
            pass
        L.c = None
        time.sleep(0.5 * 2**k)
    raise RuntimeError("fetch failed " + p)


class Vol:
    def __init__(s, z, cap=350, n=32):
        s.z = z
        s.shape = json.loads(get(z + "0/.zarray"))["shape"]
        s.C = OrderedDict()
        s.cap = cap
        s.ex = ThreadPoolExecutor(n)
        s.got = 0

    def one(s, c):
        b = get(f"{s.z}0/{c[0]}/{c[1]}/{c[2]}")
        return None if b is None else np.frombuffer(b, "u1").reshape(128, 128, 128)

    def ensure(s, cs):
        m = [c for c in cs if c not in s.C]
        for c, a in zip(m, s.ex.map(s.one, m)):
            s.C[c] = a
            s.got += 1
        for c in cs:
            s.C.move_to_end(c)
        while len(s.C) > max(s.cap, len(cs)):
            s.C.popitem(last=False)
