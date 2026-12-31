#!/usr/bin/env python3
import json, gzip, time, threading, shutil, subprocess, os, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import numcodecs

ROOT = Path('/workspace/ink3d')
PLANES = ROOT / 'labels' / 'planes'
WORK = Path('/workspace/hfsync')
WORK.mkdir(parents=True, exist_ok=True)
ENTRIES = json.loads(gzip.decompress(Path('/workspace/ink3d/label_entries.json.gz').read_bytes()))
VAL = {'pherc0139-w016','pherc0814-46527','pherc1667-w029'}
ALIGNED = ['pherc0139-w016','pherc0139-w017','pherc0139-w028','pherc0139-w029','pherc0139-w035',
 'pherc0139-w039','pherc0139-w040','pherc0139-w041','pherc0139-w043','pherc0814-46527',
 'pherc1667-w013','pherc1667-w018','pherc1667-w023','pherc1667-w028','pherc1667-w029','pherc1667-w031',
 'phercparis4-w00','phercparis4-w01','phercparis4-w02','phercparis4-w03','phercparis4-w05','phercparis4-w06','phercparis4-w07','phercparis4-w09']
NATIVE = ['w035','w039','w040','w041','w044']
TASKS=[]
for folder,names,zp in [('aligned-scrollprizeorg-21slices',ALIGNED,10),('native9-scrollprizeorg-21slices',NATIVE,14)]:
    for name in names:
        for kind in ['inklabels','supervision_mask']+(['validation_mask'] if name in VAL else []):
            TASKS.append((name,kind,zp))

LOG_LOCK = threading.Lock()
def log(*a):
    with LOG_LOCK:
        print(time.strftime('%H:%M:%S'), *a, flush=True)

def run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

def process(item):
    name, kind, zp, key, e = item
    t0 = time.time()
    rel = e['rel']
    base = rel.rsplit('/',1)[-1]     # e.g. phercparis4-w00_inklabels.zarr
    parent_rel = rel.rsplit('/',1)[0]
    src = 'hf://buckets/scrollprize/datasets/' + parent_rel
    work = WORK / key
    if work.exists(): shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # dry run to get plan
    plan_path = work / 'plan_full.jsonl'
    for attempt in range(4):
        r = run(['hf','sync', src, str(work/'data'), '--include', f'{base}/0/**', '--dry-run'])
        if r.returncode == 0 and plan_path.write_text(r.stdout) is not None:
            break
        time.sleep(2*(attempt+1))
    else:
        raise RuntimeError(f'dryrun fail {key}: {r.stderr[-300:]}')
    keep = set(f'{base}/0/0.{r}.{c}' for r,c in e['entries'])
    keep.add(f'{base}/0/.zarray')
    fplan = work / 'plan_f.jsonl'
    n_ops = 0
    with open(plan_path) as fi, open(fplan,'w') as fo:
        for line in fi:
            o = json.loads(line)
            if o.get('type') == 'header':
                fo.write(line); continue
            if o.get('type') == 'operation' and o.get('path') in keep:
                fo.write(line); n_ops += 1
    # apply with retries
    for attempt in range(5):
        r = run(['hf','sync','--apply', str(fplan)], timeout=900)
        if r.returncode == 0:
            break
        time.sleep(3*(attempt+1))
    else:
        raise RuntimeError(f'apply fail {key}: {r.stderr[-300:]}')
    # build dense plane
    shape = e['shape']; plane = np.zeros((shape[1], shape[2]), dtype=np.uint8)
    codec = numcodecs.get_codec(e['compressor']) if e.get('compressor') else None
    chunks = e['chunks']; cdir = work/'data'/base/'0'
    nfound = 0
    for r,c in e['entries']:
        p = cdir / f'0.{r}.{c}'
        if not p.exists():
            raise RuntimeError(f'missing chunk {p}')
        raw = p.read_bytes()
        buf = codec.decode(raw) if codec else raw
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(chunks)[zp]
        h = min(chunks[1], plane.shape[0]-r*chunks[1]); w = min(chunks[2], plane.shape[1]-c*chunks[2])
        plane[r*chunks[1]:r*chunks[1]+h, c*chunks[2]:c*chunks[2]+w] = arr[:h,:w]
        nfound += 1
    np.save(PLANES/f'{key}.npy', plane)
    meta = dict(name=name, kind=kind, rel=rel, shape=e['shape'], chunks=e['chunks'], zplane=zp,
                n_chunks_listed=len(e['entries']), nonzero_px=int((plane>0).sum()),
                values={str(int(v)):int(cc) for v,cc in zip(*np.unique(plane, return_counts=True))})
    (PLANES/f'{key}.meta.json').write_text(json.dumps(meta, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    log('saved', name, kind, 'chunks', len(e['entries']), 'nonzero', meta['nonzero_px'], 't', round(time.time()-t0,1))
    return key

def main():
    t0 = time.time()
    pending = []
    for name,kind,zp in TASKS:
        key = f'{name}__{kind}'
        if key not in ENTRIES: continue
        if (PLANES/f'{key}.npy').exists() and (PLANES/f'{key}.meta.json').exists(): continue
        pending.append((name,kind,zp,key,ENTRIES[key]))
    log('pending', len(pending), 'chunks', sum(len(x[4]['entries']) for x in pending))
    # process big arrays first, 3 concurrent
    pending.sort(key=lambda x: -len(x[4]['entries']))
    errs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(process, it): it for it in pending}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                fut.result()
            except Exception as ex:
                errs.append((it[3], repr(ex)))
                log('ERROR', it[3], repr(ex)[:300])
    log('done pending', len(pending), 'errors', len(errs), 't', round(time.time()-t0,1))
    if errs:
        log('ERRORS', errs)
    # SURVEY
    log('building survey...')
    survey = {}
    for name in ALIGNED+NATIVE:
        folder = 'native9-scrollprizeorg-21slices' if name in NATIVE else 'aligned-scrollprizeorg-21slices'
        ink = np.load(PLANES/f'{name}__inklabels.npy', mmap_mode='r')
        mask = np.load(PLANES/f'{name}__supervision_mask.npy', mmap_mode='r')
        vp = PLANES/f'{name}__validation_mask.npy'
        val = np.load(vp, mmap_mode='r') if vp.exists() else None
        H, W = ink.shape; tile = 128; tr = H//tile; tc = W//tile
        tile_list = []; known_tiles = 0; ink_tiles = 0; known_px = 0; ink_px = 0
        inkb_all = np.asarray(ink>0); known_all = np.asarray(mask>0)
        vb_all = np.asarray(val>0) if val is not None else None
        for r in range(tr):
            r0 = r*tile; r1 = r0+tile
            for c in range(tc):
                c0 = c*tile; c1 = c0+tile
                m = known_all[r0:r1, c0:c1]; i = inkb_all[r0:r1, c0:c1]
                k = int(np.count_nonzero(m)); p = int(np.count_nonzero(i)); pk = int(np.count_nonzero(i&m))
                if k == 0 and p == 0: continue
                t = dict(r=r, c=c, known=k, ink=pk, ink_all=p)
                if vb_all is not None:
                    v = vb_all[r0:r1, c0:c1]
                    t.update(val_px=int(np.count_nonzero(v)), val_known=int(np.count_nonzero(v&m)), val_ink=int(np.count_nonzero(v&i)))
                tile_list.append(t)
                known_tiles += k>0; ink_tiles += p>0; known_px += k; ink_px += pk
        vstat = None
        if vb_all is not None:
            vstat = dict(px=int(vb_all.sum()), tiles_in_list=int(sum(1 for t in tile_list if t.get('val_px',0)>0)),
                         overlap_known=int((vb_all&known_all).sum()), overlap_ink=int((vb_all&inkb_all).sum()))
        s = dict(name=name, folder=folder, zplane=10 if name not in NATIVE else 14, shape=[int(H),int(W)],
                 mask_values={str(int(v)):int(cc) for v,cc in zip(*np.unique(mask,return_counts=True))},
                 ink_values={str(int(v)):int(cc) for v,cc in zip(*np.unique(ink,return_counts=True))},
                 known_px=known_px, ink_px=ink_px, known_px_raw=int(known_all.sum()), ink_px_raw=int(inkb_all.sum()),
                 n_tiles=len(tile_list), known_tiles=int(known_tiles), ink_tiles=int(ink_tiles), validation=vstat)
        survey[name] = s
        (PLANES/f'{name}__tiles.json').write_text(json.dumps(tile_list))
        log('SURVEY', name, 'shape', [H,W], 'tiles', len(tile_list), 'known', known_px, 'ink', ink_px, 'ink_tiles', int(ink_tiles), 'val', vstat['px'] if vstat else 0)
    (ROOT/'labels'/'survey.json').write_text(json.dumps(survey, indent=1))
    log('ALL DONE', round(time.time()-t0,1))

if __name__ == '__main__':
    main()
