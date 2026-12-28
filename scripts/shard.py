import os, render as RR, ctypes, json, threading, time, numpy as np, http.client, urllib.parse as q

ROOT = os.environ.get("SCROLL_WORK", os.path.expanduser("~/.cache/papyrusdrift"))
LIB = os.environ.get("VCD_LIBRARY", os.path.join(ROOT, "code/vcd_build/libvcd.dylib"))
from functools import lru_cache


@lru_cache(maxsize=1)
def _vcd():
    # Saved mesh analysis does not require the native volume codec.
    if not os.path.isfile(LIB):
        raise FileNotFoundError(
            "Set VCD_LIBRARY to the shared library that exports vc_decompress. See GUIDE.md."
        )
    lib = ctypes.CDLL(LIB)
    lib.vc_decompress.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.vc_decompress.restype = ctypes.c_int
    return lib


def rng(p, h):
    L = RR.L
    for k in range(6):
        try:
            if not getattr(L, "c", None):
                L.c = http.client.HTTPSConnection(RR.H, timeout=40, context=RR.CTX)
            L.c.request(
                "GET",
                "/" + q.quote(p),
                headers={"User-Agent": "research-script/1.0", "Range": "bytes=" + h},
            )
            r = L.c.getresponse()
            b = r.read()
            if r.status == 206:
                return b
            if r.status in (403, 404):
                return None
        except Exception:
            pass
        L.c = None
        time.sleep(0.5 * 2**k)
    raise RuntimeError("range failed " + p)


class SVol(RR.Vol):
    """same interface as Vol, 128^3 blocks built from 64^3 compressed sub-blocks; only sub-blocks listed in need are fetched"""

    def __init__(s, z, lvl=0, cap=600, n=32, tag=None):
        s.tag = tag
        os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)
        s.z = f"{z}{lvl}/"
        m = json.loads(RR.get(s.z + "zarr.json"))
        s.meta = m
        s.shape = m["shape"]
        s.S = m["chunk_grid"]["configuration"]["chunk_shape"][0]
        c = m["codecs"][0]["configuration"]
        s.c = c["chunk_shape"][0]
        s.k = s.S // s.c
        s.crc = 4 * any(x["name"] == "crc32c" for x in c["index_codecs"])
        s.end = c.get("index_location", "end") == "end"
        s.C = RR.OrderedDict()
        s.cap = cap
        s.ex = RR.ThreadPoolExecutor(n)
        s.got = 0
        s.bytes = 0
        s.I = {}
        s.lk = threading.Lock()
        s.klk = {}

    def index(s, h):
        with s.lk:
            l = s.klk.setdefault(h, threading.Lock())
        with l:
            if h not in s.I:
                n = 16 * s.k**3 + s.crc
                b = rng(
                    f"{s.z}c/{h[0]}/{h[1]}/{h[2]}", f"-{n}" if s.end else f"0-{n - 1}"
                )
                s.I[h] = (
                    None
                    if b is None
                    else np.frombuffer(b[: 16 * s.k**3], "<u8").reshape(
                        s.k, s.k, s.k, 2
                    )
                )
        return s.I[h]

    def one(s, c):
        h = tuple(x // s.k for x in c)
        I = s.index(h)
        if I is None:
            return None
        o, n = map(int, I[tuple(x % s.k for x in c)])
        if o == 2**64 - 1:
            return None
        fn = f"{ROOT}/cache/{s.tag}_{c[0]}_{c[1]}_{c[2]}" if s.tag else None
        if fn and os.path.exists(fn):
            b = open(fn, "rb").read()
        else:
            b = rng(f"{s.z}c/{h[0]}/{h[1]}/{h[2]}", f"{o}-{o + n - 1}")
            s.bytes += n
            if fn:
                open(fn + f".{threading.get_ident()}", "wb").write(b)
                os.replace(fn + f".{threading.get_ident()}", fn)
        a = np.empty((s.c,) * 3, "u1")
        if _vcd().vc_decompress(b, n, a.ctypes.data, a.size) != 1:
            raise ValueError("Could not decode volume chunk")
        return a

    def sample(s, P):
        E = s.c
        sh = int(np.log2(E))
        Q = P.reshape(-1, 3)
        f = np.floor(Q).astype("i8")
        lo = np.maximum(f.min(0), 0)
        hi = f.max(0) + 2
        e = lambda a: np.unique(
            (a[:, 0] >> sh) * 10**8 + (a[:, 1] >> sh) * 10**4 + (a[:, 2] >> sh)
        )
        k = np.unique(
            np.concatenate(
                [
                    e(f + np.array(o))
                    for o in (
                        (0, 0, 0),
                        (1, 1, 1),
                        (0, 0, 1),
                        (0, 1, 0),
                        (1, 0, 0),
                        (0, 1, 1),
                        (1, 0, 1),
                        (1, 1, 0),
                    )
                ]
            )
        )
        cs = [(int(a // 10**8), int(a // 10**4 % 10**4), int(a % 10**4)) for a in k]
        s.ensure(cs)
        B = np.zeros(hi - lo, "u1")
        for c in cs:
            a = s.C[c]
            if a is None:
                continue
            o = np.array(c) * E
            x = np.maximum(lo, o)
            y = np.minimum(hi, o + E)
            if (y > x).all():
                B[tuple(slice(i, j) for i, j in zip(x - lo, y - lo))] = a[
                    tuple(slice(i, j) for i, j in zip(x - o, y - o))
                ]
        return RR.map_coordinates(B, np.moveaxis(P - lo, -1, 0), order=1, output="f4")
