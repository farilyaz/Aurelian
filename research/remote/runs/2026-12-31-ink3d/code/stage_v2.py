#!/usr/bin/env python3
"""Stage 21x128x128 uint8 surface cubes for all label/mask tiles needed for train/val."""
import json, time, threading, sys, os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import requests
from requests.adapters import HTTPAdapter
import numcodecs

ROOT = Path('/workspace/ink3d')
LAB = ROOT / 'labels' / 'planes'
CACHE = ROOT / 'cache_v2'
CACHE.mkdir(parents=True, exist_ok=True)
(ROOT/'logs').mkdir(parents=True, exist_ok=True)
S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
SOURCES = json.load(open(ROOT / 'sources_full.json'))
SURVEY = json.load(open(ROOT / 'labels' / 'survey.json'))
TILE = 128
NATIVE = {'w035','w039','w040','w041','w044'}
HOLDOUT = ['pherc0139-w043', 'pherc1667-w031', 'phercparis4-w09']
VALMASK = ['pherc0139-w016', 'pherc0814-46527', 'pherc1667-w029']
ALL = list(SURVEY.keys())

def scroll_of(name):
    if name.startswith('pherc0139') or name in NATIVE: return '0139'
    if name.startswith('pherc1667'): return '1667'
    if name.startswith('phercparis4'): return 'Paris4'
    if name.startswith('pherc0814'): return '0814'
    raise KeyError(name)

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

_tls = threading.local()
def session():
    s = getattr(_tls, 's', None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount('https://', ad)
        _tls.s = s
    return s

def fetch_tile(name, r, c, local_idx):
    src = SOURCES[name]
    url = S3 + src['surface'] + src['level'] + (f'0/{r}/{c}' if src['sep'] == '/' else f'0.{r}.{c}')
    raw = None; last_err = None
    for attempt in range(8):
        try:
            resp = session().get(url, timeout=90)
            if resp.status_code == 200:
                raw = resp.content; break
            if resp.status_code == 404:
                return name, local_idx, None, 'missing'
            last_err = f'HTTP {resp.status_code}'
            time.sleep(min(8, 0.5 * (2 ** attempt)))
        except Exception as e:
            last_err = repr(e)[:120]
            time.sleep(min(8, 0.5 * (2 ** attempt)))
    if raw is None:
        return name, local_idx, None, f'error {last_err}'
    try:
        comp = src['compressor']
        if comp:
            buf = numcodecs.get_codec(comp).decode(raw)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(tuple(src['chunks']))
        else:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(tuple(src['chunks']))
        if src['native']:
            cube = np.ascontiguousarray(arr[4:25])
        else:
            cube = np.rint(arr[13:97].reshape(21, 4, TILE, TILE).mean(axis=1, dtype=np.float32)).astype(np.uint8)
        if not cube.any():
            return name, local_idx, None, 'zero'
        return name, local_idx, cube, 'ok'
    except Exception as e:
        return name, local_idx, None, f'decode {e!r}'

def main():
    cfg = json.load(open(ROOT / 'stage_cfg.json'))
    workers = int(cfg.get('download_workers', 16))
    t0 = time.time()
    # selection from tile lists
    train_entries = {}   # name -> list of tile dicts (subset of tiles.json entries)
    val_groups = {}
    stage_tiles = {}     # name -> dict[(r,c)] = tile dict
    for name in ALL:
        tiles = json.loads((LAB / f'{name}__tiles.json').read_text())
        if name in HOLDOUT:
            sel = [t for t in tiles if t.get('known', 0) > 0]
            val_groups[f'holdout:{name}'] = [(t['r'], t['c']) for t in sel]
            for t in sel:
                t['flags'] = ['holdout']
            stage_tiles[name] = {(t['r'], t['c']): dict(t) for t in sel}
            log('holdout tiles', name, len(sel))
        else:
            sel = [t for t in tiles if t.get('known', 0) > 0]
            vt = [t for t in tiles if t.get('val_px', 0) > 0] if name in VALMASK else []
            if name in VALMASK:
                val_groups[f'valmask:{name}'] = [(t['r'], t['c']) for t in vt]
            st = {}
            for t in sel:
                st[(t['r'], t['c'])] = dict(r=t['r'], c=t['c'], flags=['train'])
                for k in ('known','ink','ink_all','val_px','val_known','val_ink'):
                    if k in t: st[(t['r'],t['c'])][k] = t[k]
            for t in vt:
                rc = (t['r'], t['c'])
                if rc not in st:
                    st[rc] = dict(r=t['r'], c=t['c'], flags=[])
                    for k in ('known','ink','ink_all','val_px','val_known','val_ink'):
                        if k in t: st[rc][k] = t[k]
                st[rc]['flags'].append('valmask')
            stage_tiles[name] = st
            train_entries[name] = [(t['r'], t['c']) for t in sel]
            log('train tiles', name, len(sel), 'valmask tiles', len(vt))
    total_stage = sum(len(v) for v in stage_tiles.values())
    log('total tiles to stage', total_stage, 'workers', workers)
    if '--select-only' in sys.argv:
        return

    manifest_segments = {}
    order = sorted(stage_tiles, key=lambda n: -len(stage_tiles[n]))
    pool = ThreadPoolExecutor(max_workers=workers)
    done_total = 0
    for name in order:
        st = stage_tiles[name]
        rcs = sorted(st.keys())
        n = len(rcs)
        meta_path = CACHE / f'{name}.json'
        arr_path = CACHE / f'{name}.npy'
        if meta_path.exists() and arr_path.exists():
            meta = json.load(open(meta_path))
            if meta.get('n') == n:
                log('cache exists', name, n)
                manifest_segments[name] = meta
                continue
        for li, rc in enumerate(rcs):
            st[rc]['local_idx'] = li
        mm = np.memmap(arr_path, dtype=np.uint8, mode='w+', shape=(n, 21, TILE, TILE))
        t1 = time.time()
        futs = [pool.submit(fetch_tile, name, rc[0], rc[1], st[rc]['local_idx']) for rc in rcs]
        n_ok = n_miss = n_err = n_zero = 0
        errs = []
        for k, fut in enumerate(as_completed(futs)):
            sname, li, cube, status = fut.result()
            rc = rcs[li]
            if cube is not None:
                mm[li] = cube
                st[rc]['valid'] = True
                n_ok += 1
            else:
                st[rc]['valid'] = False
                if status == 'missing': n_miss += 1
                elif status == 'zero': n_zero += 1
                else:
                    n_err += 1
                    if len(errs) < 5: errs.append((rc, status))
            if (k+1) % 200 == 0 or (k+1) == n:
                log(f'{name} {k+1}/{n} ok={n_ok} miss={n_miss} zero={n_zero} err={n_err} t={time.time()-t1:.1f}s rate={(k+1)/(time.time()-t1):.1f}/s')
        mm.flush(); del mm
        tiles_list = [st[rc] for rc in rcs]
        meta = dict(name=name, n=n, shape=[n,21,TILE,TILE], dtype='uint8', rcs=[list(rc) for rc in rcs],
                    valid=[bool(st[rc]['valid']) for rc in rcs], tiles=tiles_list,
                    n_ok=n_ok, n_missing=n_miss, n_zero=n_zero, n_error=n_err,
                    elapsed_s=round(time.time()-t1,1), scroll=scroll_of(name))
        meta_path.write_text(json.dumps(meta))
        manifest_segments[name] = meta
        if errs: log('errors sample', name, errs)
        done_total += n
        del futs
        log('SEGMENT DONE', name, 'cum_tiles', done_total, '/', total_stage, 'elapsed', round(time.time()-t0,1))
    pool.shutdown()

    # manifest
    train_tiles = []
    for name, rcs in train_entries.items():
        meta = manifest_segments[name]
        idx = {tuple(rc): i for i, rc in enumerate(meta['rcs'])}
        for rc in rcs:
            li = idx[rc]
            if not meta['valid'][li]: continue
            t = meta['tiles'][li]
            train_tiles.append(dict(seg=name, local_idx=li, r=rc[0], c=rc[1],
                                    known=int(t.get('known',0)), ink=int(t.get('ink',0)),
                                    val_px=int(t.get('val_px',0)), scroll=scroll_of(name)))
    val_manifest = {}
    for g, rcs in val_groups.items():
        lst = []
        for name in ALL:
            pass
        seg = g.split(':',1)[1]
        meta = manifest_segments[seg]
        idx = {tuple(rc): i for i, rc in enumerate(meta['rcs'])}
        for rc in rcs:
            li = idx[rc]
            if not meta['valid'][li]: continue
            lst.append(dict(seg=seg, local_idx=li, r=rc[0], c=rc[1]))
        val_manifest[g] = lst
    manifest = dict(train_tiles=train_tiles, val_groups=val_manifest, holdout=HOLDOUT, valmask=VALMASK,
                    scrolls={n: scroll_of(n) for n in manifest_segments},
                    segments={n: dict(n=v['n'], n_ok=v['n_ok'], n_missing=v['n_missing'], n_zero=v['n_zero'], n_error=v['n_error'], scroll=scroll_of(n)) for n,v in manifest_segments.items()})
    (CACHE / 'manifest.json').write_text(json.dumps(manifest))
    log('MANIFEST train_tiles', len(train_tiles), 'val_groups', {k: len(v) for k,v in val_manifest.items()})
    log('STAGING DONE total', round(time.time()-t0,1))

if __name__ == '__main__':
    main()
