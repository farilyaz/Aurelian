#!/usr/bin/env python3
"""Train hybrid local-3D-stem + 2D U-Net ink detector on staged 9um surface cubes (v2)."""
import argparse, json, math, os, random, sys, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path('/workspace/ink3d')
LAB = ROOT / 'labels' / 'planes'
CACHE = ROOT / 'cache_v2'

# ----------------------------- model -----------------------------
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
    return HybridUNet(ch=tuple(cfg.get('channels',(32,64,128,256))), stem=int(cfg.get('stem',16)),
                      bottleneck=int(cfg.get('bottleneck',384)))

# ----------------------------- normalization -----------------------------
def normalize_crop(window):
    """Robust MAD normalization matching vesuvius normalize_robust (per 17-slice crop)."""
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
    arr -= median
    arr /= scale
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

# ----------------------------- dataset -----------------------------
class TileDataset(Dataset):
    def __init__(self, manifest, seed=0):
        self.tiles = manifest['train_tiles']
        self.segs = sorted(set(t['seg'] for t in self.tiles))
        self.cache = {s: np.memmap(CACHE / f'{s}.npy', dtype=np.uint8, mode='r', shape=(manifest['segments'][s]['n'], 21, 128, 128)) for s in self.segs}
        self.ink = {s: np.load(LAB / f'{s}__inklabels.npy', mmap_mode='r') for s in self.segs}
        self.mask = {s: np.load(LAB / f'{s}__supervision_mask.npy', mmap_mode='r') for s in self.segs}
        self.valmask = {}
        for s in self.segs:
            p = LAB / f'{s}__validation_mask.npy'
            if p.exists():
                self.valmask[s] = np.load(p, mmap_mode='r')
        self.seed = seed
    def __len__(self):
        return len(self.tiles)
    def __getitem__(self, idx):
        t = self.tiles[idx]
        seg = t['seg']; li = t['local_idx']; r = t['r']; c = t['c']
        cube = np.array(self.cache[seg][li], dtype=np.uint8)  # 21,128,128
        r0 = r*128; c0 = c*128
        lab = np.asarray(self.ink[seg][r0:r0+128, c0:c0+128] > 0)
        known = np.asarray(self.mask[seg][r0:r0+128, c0:c0+128] > 0)
        if seg in self.valmask:
            known = known & ~np.asarray(self.valmask[seg][r0:r0+128, c0:c0+128] > 0)
        if random.random() < 0.5:
            cube = cube[:, :, ::-1]; lab = lab[:, ::-1]; known = known[:, ::-1]
        if random.random() < 0.5:
            cube = cube[:, ::-1, :]; lab = lab[::-1, :]; known = known[::-1, :]
        k = random.randrange(4)
        if k:
            cube = np.rot90(cube, k, axes=(1, 2)); lab = np.rot90(lab, k); known = np.rot90(known, k)
        start = random.randrange(5)  # 0..4 -> 17-of-21 z window
        window = cube[start:start+17]
        x = normalize_crop(window)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(lab.astype(np.float32)), torch.from_numpy(known.astype(np.float32))

def worker_init_fn(wid):
    base = torch.initial_seed() % (2**31)
    random.seed(base + 1009 * (wid + 1))
    np.random.seed((base + 9176 * (wid + 1)) % (2**32 - 1))

class QuotaBatchSampler:
    def __init__(self, scroll_to_indices, quota, batch_size, max_steps, seed=0):
        self.scroll_to_indices = scroll_to_indices
        self.batch_size = int(batch_size)
        self.max_steps = int(max_steps)
        scrolls = [s for s in quota if len(scroll_to_indices.get(s, [])) > 0]
        qsum = sum(quota[s] for s in scrolls)
        raw = {s: quota[s] / qsum * self.batch_size for s in scrolls}
        counts = {s: int(math.floor(raw[s])) for s in scrolls}
        rem = self.batch_size - sum(counts.values())
        order = sorted(scrolls, key=lambda s: (raw[s] - math.floor(raw[s]), quota[s]), reverse=True)
        for s in order[:rem]:
            counts[s] += 1
        # if any scroll has fewer tiles than desired, move mass to largest remaining
        changed = True
        while changed:
            changed = False
            for s in list(counts):
                avail = len(scroll_to_indices.get(s, []))
                if counts[s] > avail:
                    excess = counts[s] - avail
                    counts[s] = avail
                    others = [o for o in scrolls if len(scroll_to_indices.get(o, [])) > counts[o]]
                    for o in sorted(others, key=lambda o: -quota[o]):
                        if excess <= 0: break
                        room = len(scroll_to_indices[o]) - counts[o]
                        add = min(room, excess)
                        counts[o] += add; excess -= add
                    counts[s] = counts[s] if counts[s] > 0 else counts[s]
                    changed = True
                    break
        total = sum(counts.values())
        if total != self.batch_size:
            # fallback: fill remaining from largest pools
            for s in sorted(scrolls, key=lambda s: -len(scroll_to_indices[s])):
                if total >= self.batch_size: break
                room = len(scroll_to_indices[s]) - counts.get(s, 0)
                add = min(room, self.batch_size - total)
                if add > 0:
                    counts[s] = counts.get(s, 0) + add; total += add
        self.counts = {s: c for s, c in counts.items() if c > 0}
        self.rng = random.Random(seed)
    def __iter__(self):
        for _ in range(self.max_steps):
            batch = []
            for s, cnt in self.counts.items():
                idxs = self.scroll_to_indices[s]
                for _ in range(cnt):
                    batch.append(idxs[self.rng.randrange(len(idxs))])
            yield batch
    def __len__(self):
        return self.max_steps

# ----------------------------- loss & metrics -----------------------------
def masked_loss(logits, target, known, bce_smooth=0.5, weight_ce=1.0, weight_dice=0.25):
    valid = known > 0.5
    denom = valid.sum().clamp_min(1.0)
    if bce_smooth > 0:
        tgt = target * (1.0 - bce_smooth) + 0.5 * bce_smooth
    else:
        tgt = target
    bce = (F.binary_cross_entropy_with_logits(logits, tgt, reduction='none') * valid).sum() / denom
    p = torch.sigmoid(logits)
    inter = (p * target * valid).sum()
    dice_den = ((p + target) * valid).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (dice_den + 1.0)
    return weight_ce * bce + weight_dice * dice, bce.detach(), dice.detach()

@torch.no_grad()
def evaluate(model, manifest, device, batch_size=16, verbose=True):
    model.eval()
    cache = {}
    def get_mm(kind, seg):
        key = (kind, seg)
        if key not in cache:
            if kind == 'cache':
                cache[key] = np.memmap(CACHE / f'{seg}.npy', dtype=np.uint8, mode='r', shape=(manifest['segments'][seg]['n'], 21, 128, 128))
            else:
                if kind == 'ink': p = LAB / f'{seg}__inklabels.npy'
                elif kind == 'mask': p = LAB / f'{seg}__supervision_mask.npy'
                else: p = LAB / f'{seg}__validation_mask.npy'
                cache[key] = np.load(p, mmap_mode='r')
        return cache[key]
    results = {}
    for g, entries in manifest['val_groups'].items():
        if not entries: continue
        probs_list = []
        for bi in range(0, len(entries), batch_size):
            chunk = entries[bi:bi+batch_size]
            xs = []
            for e in chunk:
                cube = np.asarray(get_mm('cache', e['seg'])[e['local_idx']], dtype=np.uint8)
                xs.append(normalize_crop(cube[2:19]))
            x = torch.from_numpy(np.stack(xs)).unsqueeze(1).to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(x)
            probs_list.append(torch.sigmoid(logits.float()).cpu().numpy().reshape(-1))
        probs = np.concatenate(probs_list, axis=0)
        ys = []; vs = []
        for e in entries:
            seg = e['seg']; r0 = e['r']*128; c0 = e['c']*128
            ink = np.asarray(get_mm('ink', seg)[r0:r0+128, c0:c0+128] > 0)
            if g.startswith('valmask:'):
                valid = np.asarray(get_mm('valmask', seg)[r0:r0+128, c0:c0+128] > 0)
            else:
                valid = np.asarray(get_mm('mask', seg)[r0:r0+128, c0:c0+128] > 0)
            ys.append(ink[valid]); vs.append(valid.reshape(-1))
        y = np.concatenate(ys).astype(np.uint8)
        probs = probs[np.concatenate(vs)]
        if y.sum() == 0 or y.sum() == len(y):
            metrics = dict(n=int(len(y)), pos=int(y.sum()))
        else:
            ap = float(average_precision_score(y, probs))
            auc = float(roc_auc_score(y, probs))
            best_bal = -1.0; best_thr = 0.5
            for thr in np.linspace(0.05, 0.95, 19):
                yhat = probs >= thr
                tpr = float(((yhat == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
                tnr = float(((yhat == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
                bal = 0.5 * (tpr + tnr)
                if bal > best_bal:
                    best_bal = bal; best_thr = float(thr)
            yhat = probs >= 0.5
            tpr05 = float(((yhat == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
            tnr05 = float(((yhat == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
            metrics = dict(n=int(len(y)), pos=int(y.sum()), prevalence=float(y.mean()),
                           ap=ap, auroc=auc, bal_acc=best_bal, bal_thr=best_thr,
                           bal_acc_05=0.5*(tpr05+tnr05),
                           mean_prob_pos=float(probs[y==1].mean()), mean_prob_neg=float(probs[y==0].mean()))
        results[g] = metrics
        if verbose:
            print(f"[eval] {g}: n={metrics.get('n')} pos={metrics.get('pos')} AP={metrics.get('ap', float('nan')):.4f} AUROC={metrics.get('auroc', float('nan')):.4f} bal={metrics.get('bal_acc', float('nan')):.4f} bal05={metrics.get('bal_acc_05', float('nan')):.4f}", flush=True)
    def macro(prefix):
        vals = [m['ap'] for g, m in results.items() if g.startswith(prefix) and 'ap' in m]
        return float(np.mean(vals)) if vals else float('nan')
    def macro_key(prefix, key):
        vals = [m[key] for g, m in results.items() if g.startswith(prefix) and key in m]
        return float(np.mean(vals)) if vals else float('nan')
    summary = dict(groups=results,
                   valmask_macro_ap=macro('valmask:'), valmask_macro_auroc=macro_key('valmask:','auroc'), valmask_macro_bal=macro_key('valmask:','bal_acc'),
                   holdout_macro_ap=macro('holdout:'), holdout_macro_auroc=macro_key('holdout:','auroc'), holdout_macro_bal=macro_key('holdout:','bal_acc'),
                   all_macro_ap=macro(''))
    model.train()
    return summary

# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seconds', type=float, default=3600.0)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--optimizer', default='adamw', choices=['adamw','sgd'])
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--momentum', type=float, default=0.99)
    ap.add_argument('--warmup-steps', type=int, default=500)
    ap.add_argument('--min-lr-frac', type=float, default=0.02)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--channels', type=int, nargs='+', default=[32,64,128,256])
    ap.add_argument('--stem', type=int, default=16)
    ap.add_argument('--bottleneck', type=int, default=384)
    ap.add_argument('--bce-smooth', type=float, default=0.5)
    ap.add_argument('--dice-weight', type=float, default=0.25)
    ap.add_argument('--no-eval', action='store_true')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--resume', default='')
    args = ap.parse_args()
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / 'log.txt', 'a')
    def log(*a):
        s = ' '.join(str(x) for x in a)
        line = time.strftime('%H:%M:%S') + ' ' + s
        print(line, flush=True); logf.write(line + '\n'); logf.flush()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    manifest = json.load(open(CACHE / 'manifest.json'))
    config = dict(vars(args))
    config['train_tiles'] = len(manifest['train_tiles'])
    config['val_groups'] = {k: len(v) for k,v in manifest['val_groups'].items()}
    log('CONFIG', json.dumps(config))
    model_cfg = dict(channels=args.channels, stem=args.stem, bottleneck=args.bottleneck)
    model = build_model(model_cfg).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    log('MODEL params', nparams)
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state'], strict=True)
        log('RESUMED from', args.resume, 'step', ck.get('step'))
    if args.eval_only:
        ev = evaluate(model, manifest, device)
        log('EVAL_ONLY', json.dumps(ev))
        (run_dir / 'eval_only.json').write_text(json.dumps(ev, indent=1))
        return
    if args.optimizer == 'adamw':
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9,0.999))
    else:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, nesterov=True, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda')
    ds = TileDataset(manifest, seed=args.seed)
    scroll_to_indices = {}
    for i, t in enumerate(manifest['train_tiles']):
        scroll_to_indices.setdefault(t['scroll'], []).append(i)
    quota = {'0139': 29.0, '1667': 22.0, 'Paris4': 11.0, '0814': 2.0}
    max_steps = args.max_steps if args.max_steps > 0 else 10_000_000
    sampler = QuotaBatchSampler(scroll_to_indices, quota, args.batch_size, max_steps, seed=args.seed)
    log('sampler counts', sampler.counts, 'tiles_by_scroll', {k: len(v) for k,v in scroll_to_indices.items()})
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                        persistent_workers=(args.workers > 0), prefetch_factor=4 if args.workers > 0 else None,
                        worker_init_fn=worker_init_fn if args.workers > 0 else None)
    history_path = run_dir / 'history.jsonl'
    histf = open(history_path, 'a')
    def write_hist(obj):
        histf.write(json.dumps(obj) + '\n'); histf.flush()
    t_start = time.time()
    warm_done_t = None
    step = 0
    best_score = -1.0
    best_metrics = None
    best_step = 0
    if not args.no_eval:
        t0 = time.time()
        ev = evaluate(model, manifest, device)
        log('INIT EVAL', json.dumps({k:v for k,v in ev.items() if k!='groups'}), 't', round(time.time()-t0,1))
        write_hist(dict(step=0, eval=ev, elapsed_s=0.0))
    model.train()
    it = iter(loader)
    last_log_t = time.time(); last_log_step = 0
    running = dict(loss=0.0, bce=0.0, dice=0.0, n=0)
    while True:
        elapsed = time.time() - t_start
        if elapsed >= args.seconds:
            log('TIME LIMIT reached', round(elapsed,1)); break
        if step >= args.max_steps and args.max_steps > 0:
            log('MAX STEPS reached', step); break
        batch = next(it)
        step += 1
        x, target, known = batch
        x = x.to(device, non_blocking=True); target = target.to(device, non_blocking=True); known = known.to(device, non_blocking=True)
        # intensity augmentations on GPU
        B = x.shape[0]
        gain = torch.empty(B,1,1,1, device=device).uniform_(0.8, 1.2)
        bias = torch.empty(B,1,1,1, device=device).uniform_(-0.2, 0.2)
        zscale = torch.empty(B,17,1,1, device=device).uniform_(0.92, 1.08)
        sigma = torch.empty(B,1,1,1, device=device).uniform_(0.0, 0.05)
        x = x * gain * zscale + bias
        flip = torch.where(torch.rand(B,1,1,1, device=device) < 0.1, -1.0, 1.0)
        x = x * flip
        x = x + torch.randn_like(x) * sigma
        # lr schedule
        if step <= args.warmup_steps:
            lr = args.lr * step / max(1, args.warmup_steps)
        else:
            if warm_done_t is None:
                warm_done_t = time.time()
            p = min(1.0, max(0.0, (time.time() - warm_done_t) / max(1.0, args.seconds - (warm_done_t - t_start))))
            lr = args.lr * (args.min_lr_frac + (1.0 - args.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))
        for pg in opt.param_groups:
            pg['lr'] = lr
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = model(x.unsqueeze(1))
            loss, bce, dice = masked_loss(logits, target, known, bce_smooth=args.bce_smooth, weight_dice=args.dice_weight)
        if not torch.isfinite(loss):
            log('NONFINITE loss at step', step, 'skipping'); opt.zero_grad(set_to_none=True); continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running['loss'] += float(loss.detach()); running['bce'] += float(bce); running['dice'] += float(dice); running['n'] += 1
        if step % args.log_every == 0:
            now = time.time()
            dt = now - last_log_t; dsamp = step - last_log_step
            n = running['n']
            rec = dict(step=step, elapsed_s=round(now-t_start,1), lr=lr,
                       loss=running['loss']/n, bce=running['bce']/n, dice=running['dice']/n,
                       steps_per_s=round(dsamp/max(1e-6,dt),3), samples_per_s=round(dsamp*args.batch_size/max(1e-6,dt),1))
            write_hist(dict(rec=rec))
            log('TRAIN', json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in rec.items()}))
            running = dict(loss=0.0, bce=0.0, dice=0.0, n=0)
            last_log_t = now; last_log_step = step
        if (not args.no_eval) and args.eval_every > 0 and step % args.eval_every == 0:
            t0 = time.time()
            ev = evaluate(model, manifest, device)
            now = time.time()
            rec = dict(step=step, elapsed_s=round(now-t_start,1), eval=ev, eval_seconds=round(time.time()-t0,1))
            write_hist(dict(rec=rec))
            log('EVAL', json.dumps(dict(step=step, elapsed_s=round(now-t_start,1), eval_seconds=round(time.time()-t0,1),
                 valmask_macro_ap=round(ev['valmask_macro_ap'],4), valmask_macro_auroc=round(ev['valmask_macro_auroc'],4), valmask_macro_bal=round(ev['valmask_macro_bal'],4),
                 holdout_macro_ap=round(ev['holdout_macro_ap'],4), holdout_macro_auroc=round(ev['holdout_macro_auroc'],4), holdout_macro_bal=round(ev['holdout_macro_bal'],4))))
            for g, m in ev['groups'].items():
                log(f"  {g}: n={m.get('n')} pos={m.get('pos')} AP={m.get('ap', float('nan')):.4f} AUROC={m.get('auroc', float('nan')):.4f} bal={m.get('bal_acc', float('nan')):.4f} bal05={m.get('bal_acc_05', float('nan')):.4f}")
            score = ev['valmask_macro_ap'] if math.isfinite(ev['valmask_macro_ap']) else -1.0
            ckpt = dict(model_state=model.state_dict(), model_cfg=model_cfg, step=step, metrics=ev, config=config)
            torch.save(ckpt, run_dir / 'last.pt')
            if score > best_score:
                best_score = score; best_metrics = ev; best_step = step
                torch.save(ckpt, run_dir / 'best_valmask.pt')
                log('NEW BEST valmask_macro_ap', round(best_score,4), 'step', step)
            if step % 10000 == 0:
                torch.save(ckpt, run_dir / f'step-{step:06d}.pt')
    total_elapsed = time.time() - t_start
    log('DONE steps', step, 'elapsed_s', round(total_elapsed,1), 'best_step', best_step, 'best_valmask_ap', round(best_score,4))
    fin = dict(best_step=best_step, best_valmask_ap=best_score, best_metrics=best_metrics, config=config,
               total_steps=step, total_elapsed_s=round(total_elapsed,1), final_time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (run_dir / 'final_metrics.json').write_text(json.dumps(fin, indent=1))
    log('FINAL WROTE', run_dir / 'final_metrics.json')

if __name__ == '__main__':
    main()
