#!/usr/bin/env python3
"""Inference for the hybrid 3D-stem + 2D U-Net 9um ink detector.

Examples:
  # single 21x128x128 uint8 cube
  python3 ink3d_infer.py --ckpt best_valmask.pt --cube-npy tile.npy --out-npy tile_prob.npy --out-png tile_prob.png
  # selected tiles of a public S3 segment (tiles-json: [{"r":..,"c":..}, ...] or [[r,c],...])
  python3 ink3d_infer.py --ckpt best_valmask.pt --segment phercparis4-w09 --tiles-json tiles.json --sources sources_full.json --out-npy prob.npy --out-png prob.png
  # rectangular tile range r in [r0,r1), c in [c0,c1)
  python3 ink3d_infer.py --ckpt best_valmask.pt --segment phercparis4-w09 --rect 0 40 0 140 --out-npy prob.npy
"""
import argparse, json, math, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
import requests
from requests.adapters import HTTPAdapter
try:
    import numcodecs
except Exception:
    numcodecs = None

S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'

class Stem3D(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.att = nn.Conv3d(c, 1, 1)
        nn.init.zeros_(self.att.weight); nn.init.zeros_(self.att.bias)
    def forward(self, x):
        f = self.features(x)
        w = torch.softmax(self.att(f).float(), dim=2).to(f.dtype)
        return torch.cat([(f * w).sum(2), f.amax(2)], 1)

class DC(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.GroupNorm(min(8, co), co), nn.SiLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False), nn.GroupNorm(min(8, co), co), nn.SiLU(inplace=True))
    def forward(self, x): return self.net(x)

class HybridUNet(nn.Module):
    def __init__(self, ch=(32,64,128,256), stem=16, bottleneck=384):
        super().__init__()
        self.stem = Stem3D(stem)
        c0 = 2*stem
        self.e1 = DC(c0, ch[0]); self.e2 = DC(ch[0], ch[1]); self.e3 = DC(ch[1], ch[2]); self.e4 = DC(ch[2], ch[3])
        self.b = DC(ch[3], bottleneck)
        self.pool = nn.MaxPool2d(2)
        self.u4 = nn.ConvTranspose2d(bottleneck, ch[3], 2, stride=2); self.d4 = DC(2*ch[3], ch[3])
        self.u3 = nn.ConvTranspose2d(ch[3], ch[2], 2, stride=2); self.d3 = DC(2*ch[2], ch[2])
        self.u2 = nn.ConvTranspose2d(ch[2], ch[1], 2, stride=2); self.d2 = DC(2*ch[1], ch[1])
        self.u1 = nn.ConvTranspose2d(ch[1], ch[0], 2, stride=2); self.d1 = DC(2*ch[0], ch[0])
        self.head = nn.Conv2d(ch[0], 1, 1)
    def forward(self, x):
        x = self.stem(x)
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(b), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)[:,0]

def build_model(cfg):
    return HybridUNet(ch=tuple(cfg.get('channels',(32,64,128,256))), stem=int(cfg.get('stem',16)), bottleneck=int(cfg.get('bottleneck',384)))

def normalize_crop(window):
    arr = np.asarray(window, dtype=np.float32).copy()
    flat = arr.reshape(-1)
    std_pre = float(flat.std())
    lo, hi = np.percentile(flat, [1.0, 99.0])
    np.clip(arr, lo, hi, out=arr)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        span = float(hi - lo)
        scale = abs(std_pre) if (np.isfinite(std_pre) and abs(std_pre) >= 1e-6) else (abs(span)/2.0 if (np.isfinite(span) and abs(span)/2.0 >= 1e-6) else 1.0)
    arr -= median; arr /= scale
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = build_model(ck['model_cfg']).to(device)
    model.load_state_dict(ck['model_state']); model.eval()
    return model, ck

@torch.no_grad()
def predict_cubes(model, cubes, device, tta=True, batch_size=8):
    """cubes: list of (21,128,128) uint8 or float arrays. Returns list of (128,128) float32 probability maps."""
    out = []
    for i in range(0, len(cubes), batch_size):
        chunk = cubes[i:i+batch_size]
        xs = [normalize_crop(np.asarray(c, dtype=np.float32)[2:19]) for c in chunk]
        x = np.stack(xs)
        acc = None
        # each view: (input transform, axes to flip prediction back); prediction p shape [B,H,W]
        views = [(x, ())] if not tta else [
            (x, ()),
            (x[:,:,:,::-1], (2,)),
            (x[:,:,::-1,:], (1,)),
            (x[:,:,::-1,::-1], (1,2)),
        ]
        for xv, inv_axes in views:
            xt = torch.from_numpy(np.ascontiguousarray(xv)).unsqueeze(1).to(device)
            if device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits = model(xt)
            else:
                logits = model(xt)
            p = torch.sigmoid(logits.float()).cpu().numpy()
            if inv_axes:
                p = np.flip(p, axis=tuple(a + 1 for a in inv_axes))  # B,H,W: y=1,x=2
            acc = p if acc is None else acc + p
        acc = acc / len(views)
        out.extend([acc[j].astype(np.float32) for j in range(len(chunk))])
    return out

_tls = threading.local()
def session():
    s = getattr(_tls, 's', None)
    if s is None:
        s = requests.Session(); s.mount('https://', HTTPAdapter(pool_connections=4, pool_maxsize=4)); _tls.s = s
    return s

def fetch_cube_s3(meta, r, c):
    src = meta
    url = S3 + src['surface'] + src['level'] + (f'0/{r}/{c}' if src['sep'] == '/' else f'0.{r}.{c}')
    last = None
    for attempt in range(5):
        try:
            resp = session().get(url, timeout=90)
            if resp.status_code == 404:
                return None, 'missing'
            if resp.status_code == 200:
                raw = resp.content
                comp = src.get('compressor')
                if comp:
                    buf = numcodecs.get_codec(comp).decode(raw)
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape(tuple(src['chunks']))
                else:
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(tuple(src['chunks']))
                if src['native']:
                    cube = np.ascontiguousarray(arr[4:25])
                else:
                    cube = np.rint(arr[13:97].reshape(21,4,128,128).mean(axis=1, dtype=np.float32)).astype(np.uint8)
                return cube, 'ok'
            last = f'HTTP {resp.status_code}'
            time.sleep(0.5 * (2 ** attempt))
        except Exception as e:
            last = repr(e)[:120]; time.sleep(0.5 * (2 ** attempt))
    return None, f'error {last}'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--cube-npy', default='')
    ap.add_argument('--segment', default='')
    ap.add_argument('--sources', default='/workspace/ink3d/sources_full.json')
    ap.add_argument('--tiles-json', default='')
    ap.add_argument('--rect', type=int, nargs=4, default=None, help='r0 r1 c0 c1 tile indices')
    ap.add_argument('--out-npy', required=True)
    ap.add_argument('--out-png', default='')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    device = torch.device(args.device)
    model, ck = load_model(args.ckpt, device)
    tta = not args.no_tta
    t0 = time.time()
    meta_out = dict(ckpt=args.ckpt, step=ck.get('step'), tta=tta, device=str(device))
    if args.cube_npy:
        cube = np.load(args.cube_npy)
        prob = predict_cubes(model, [cube], device, tta=tta)[0]
        np.save(args.out_npy, prob.astype(np.float16))
        meta_out.update(cube_npy=args.cube_npy, prob_mean=float(prob.mean()), prob_max=float(prob.max()))
        if args.out_png:
            from PIL import Image
            Image.fromarray((np.clip(prob,0,1)*255).astype(np.uint8)).save(args.out_png)
    else:
        if not args.segment: raise SystemExit('need --segment or --cube-npy')
        sources = json.load(open(args.sources))
        src = sources[args.segment]
        H, W = int(src['shape'][1]), int(src['shape'][2])
        if args.tiles_json:
            obj = json.load(open(args.tiles_json))
            if obj and isinstance(obj[0], dict):
                tiles = [(int(t['r']), int(t['c'])) for t in obj]
            else:
                tiles = [(int(t[0]), int(t[1])) for t in obj]
        elif args.rect:
            r0, r1, c0, c1 = args.rect
            tiles = [(r, c) for r in range(r0, min(r1, math.ceil(H/128))) for c in range(c0, min(c1, math.ceil(W/128)))]
        else:
            raise SystemExit('need --tiles-json or --rect for segment inference')
        prob_map = np.zeros((H, W), dtype=np.float32)
        exists = np.zeros((H, W), dtype=bool)
        n_ok = 0; n_missing = 0; errors = []
        pool = ThreadPoolExecutor(max_workers=args.workers)
        for bi in range(0, len(tiles), args.batch_size):
            chunk = tiles[bi:bi+args.batch_size]
            futs = [pool.submit(fetch_cube_s3, src, r, c) for r, c in chunk]
            cubes = []; keep = []
            for (r, c), fut in zip(chunk, futs):
                cube, status = fut.result()
                if cube is None:
                    if status == 'missing': n_missing += 1
                    else: errors.append((r, c, status))
                else:
                    cubes.append(cube); keep.append((r, c))
            if not cubes: continue
            probs = predict_cubes(model, cubes, device, tta=tta, batch_size=args.batch_size)
            for (r, c), p in zip(keep, probs):
                h = min(128, H - r*128); w = min(128, W - c*128)
                if h <= 0 or w <= 0: continue
                prob_map[r*128:r*128+h, c*128:c*128+w] = p[:h, :w]
                exists[r*128:r*128+h, c*128:c*128+w] = True
                n_ok += 1
            if (bi // args.batch_size) % 50 == 0:
                print(f'{args.segment}: {min(bi+args.batch_size, len(tiles))}/{len(tiles)} tiles ok={n_ok} miss={n_missing} err={len(errors)} t={time.time()-t0:.1f}s', flush=True)
        pool.shutdown()
        np.save(args.out_npy, np.where(exists, prob_map, 0).astype(np.float16))
        np.save(str(args.out_npy).replace('.npy', '_exists.npy'), exists)
        meta_out.update(segment=args.segment, tiles_requested=len(tiles), tiles_ok=n_ok, tiles_missing=n_missing,
                        n_errors=len(errors), error_sample=errors[:5], elapsed_s=round(time.time()-t0,1),
                        prob_mean=float(prob_map[exists].mean()) if exists.any() else None,
                        prob_p99=float(np.percentile(prob_map[exists], 99)) if exists.any() else None)
        if args.out_png and exists.any():
            from PIL import Image
            mn, mx = float(np.percentile(prob_map[exists], 1)), float(np.percentile(prob_map[exists], 99.5))
            scaled = np.clip((prob_map - mn) / max(1e-6, mx - mn), 0, 1)
            Image.fromarray((scaled*255).astype(np.uint8)).save(args.out_png)
    meta_path = str(args.out_npy).replace('.npy', '.json')
    Path(meta_path).write_text(json.dumps(meta_out, indent=1))
    print(json.dumps(meta_out, indent=1))

if __name__ == '__main__':
    main()
