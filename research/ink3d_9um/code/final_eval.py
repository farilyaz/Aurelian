#!/usr/bin/env python3
"""Final evaluation with optional flip TTA, baseline comparisons, and visual samples."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
import train_v2 as T

ROOT = Path('/workspace/ink3d'); LAB = ROOT/'labels'/'planes'; CACHE = ROOT/'cache_v2'

def load_mm(kind, seg, man, cache):
    key = (kind, seg)
    if key in cache: return cache[key]
    if kind == 'cache':
        arr = np.memmap(CACHE/f'{seg}.npy', dtype=np.uint8, mode='r', shape=(man['segments'][seg]['n'],21,128,128))
    elif kind == 'ink':
        arr = np.load(LAB/f'{seg}__inklabels.npy', mmap_mode='r')
    elif kind == 'mask':
        arr = np.load(LAB/f'{seg}__supervision_mask.npy', mmap_mode='r')
    else:
        arr = np.load(LAB/f'{seg}__validation_mask.npy', mmap_mode='r')
    cache[key] = arr
    return arr

def group_valid_label(g, e, man, cache):
    seg = e['seg']; r0 = e['r']*128; c0 = e['c']*128
    ink = np.asarray(load_mm('ink', seg, man, cache)[r0:r0+128, c0:c0+128] > 0)
    if g.startswith('valmask:'):
        valid = np.asarray(load_mm('valmask', seg, man, cache)[r0:r0+128, c0:c0+128] > 0)
    else:
        valid = np.asarray(load_mm('mask', seg, man, cache)[r0:r0+128, c0:c0+128] > 0)
    return ink, valid

def pixel_metrics(y, p):
    y = y.astype(np.uint8)
    if y.sum() == 0 or y.sum() == len(y):
        return dict(n=int(len(y)), pos=int(y.sum()))
    ap = float(average_precision_score(y, p)); auc = float(roc_auc_score(y, p))
    best = (-1.0, 0.5)
    for thr in np.linspace(0.05, 0.95, 37):
        yh = p >= thr
        tpr = float(((yh == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
        tnr = float(((yh == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
        bal = 0.5*(tpr+tnr)
        if bal > best[0]: best = (bal, float(thr))
    yh = p >= 0.5
    tpr = float(((yh == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
    tnr = float(((yh == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
    return dict(n=int(len(y)), pos=int(y.sum()), prevalence=float(y.mean()),
                ap=ap, auroc=auc, bal_acc=float(best[0]), bal_thr=float(best[1]),
                bal_acc_05=0.5*(tpr+tnr), tpr_05=tpr, tnr_05=tnr,
                mean_prob_pos=float(p[y==1].mean()), mean_prob_neg=float(p[y==0].mean()))

@torch.no_grad()
def predict_tile(model, cube, device, tta=True):
    x = T.normalize_crop(cube[2:19])  # 17,128,128
    views = [x]
    if tta:
        views = [x, x[:,:,::-1], x[:,::-1,:], x[:,::-1,::-1]]
    xs = np.stack([np.ascontiguousarray(v) for v in views])
    xt = torch.from_numpy(xs).unsqueeze(1).to(device)
    with torch.amp.autocast('cuda', dtype=torch.float16):
        logits = model(xt)
    p = torch.sigmoid(logits.float()).detach().cpu().numpy()
    return p.mean(axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--save-samples', default='')
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    man = json.load(open(CACHE/'manifest.json'))
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = T.build_model(ck['model_cfg']).cuda()
    model.load_state_dict(ck['model_state'])
    model.eval()
    print('loaded', args.ckpt, 'step', ck.get('step'), 'params', sum(p.numel() for p in model.parameters()))
    cache = {}
    results = {}
    group_probs = {}
    for g, entries in man['val_groups'].items():
        if not entries: continue
        t0 = time.time()
        probs_list = []
        bs = args.batch_size
        for bi in range(0, len(entries), bs):
            chunk = entries[bi:bi+bs]
            # process tiles one by one with TTA views (batch small); faster: stack all views
            views_all = []
            for e in chunk:
                cube = np.asarray(load_mm('cache', e['seg'], man, cache)[e['local_idx']], dtype=np.uint8)
                x = T.normalize_crop(cube[2:19])
                if args.no_tta:
                    views_all.append(x)
                else:
                    views_all += [x, x[:,:,::-1], x[:,::-1,:], x[:,::-1,::-1]]
            xt = torch.from_numpy(np.ascontiguousarray(np.stack(views_all))).unsqueeze(1).cuda()
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(xt)
            p = torch.sigmoid(logits.float()).detach().cpu().numpy()
            nv = 1 if args.no_tta else 4
            for i in range(len(chunk)):
                if nv == 1:
                    probs_list.append(p[i])
                else:
                    ps = p[i*4:(i+1)*4]
                    pv = [ps[0], ps[1][:,:,::-1], ps[2][:,::-1,:], ps[3][:,::-1,::-1]]
                    probs_list.append(np.mean(pv, axis=0))
        probs = np.concatenate([p.reshape(-1) for p in probs_list])
        ys = []; vs = []
        for e in entries:
            ink, valid = group_valid_label(g, e, man, cache)
            ys.append(ink[valid]); vs.append(valid.reshape(-1))
        y = np.concatenate(ys); probs = probs[np.concatenate(vs)]
        m = pixel_metrics(y, probs)
        m['seconds'] = round(time.time()-t0, 1)
        results[g] = m
        group_probs[g] = (y, probs)
        print(f"[final] {g}: n={m.get('n')} pos={m.get('pos')} AP={m.get('ap', float('nan')):.4f} AUROC={m.get('auroc', float('nan')):.4f} bal={m.get('bal_acc', float('nan')):.4f} bal05={m.get('bal_acc_05', float('nan')):.4f} meanP+={m.get('mean_prob_pos', float('nan')):.3f} meanP-={m.get('mean_prob_neg', float('nan')):.3f} ({m['seconds']}s)", flush=True)
    def macro(prefix, key='ap'):
        vals = [m[key] for g, m in results.items() if g.startswith(prefix) and key in m]
        return float(np.mean(vals)) if vals else None
    def per_scroll(prefix):
        # aggregate per prefix group type
        outd = {}
        for prefix_type in ['valmask', 'holdout']:
            yy = []; pp = []
            for g, (y, p) in group_probs.items():
                if g.startswith(prefix_type+':'):
                    yy.append(y); pp.append(p)
            if yy:
                y = np.concatenate(yy); p = np.concatenate(pp)
                outd[prefix_type] = pixel_metrics(y, p)
        return outd
    yy = np.concatenate([v[0] for v in group_probs.values()])
    pp = np.concatenate([v[1] for v in group_probs.values()])
    summary = dict(ckpt=args.ckpt, step=ck.get('step'), tta=(not args.no_tta), groups=results,
                   valmask_macro_ap=macro('valmask:'), valmask_macro_auroc=macro('valmask:','auroc'), valmask_macro_bal=macro('valmask:','bal_acc'),
                   holdout_macro_ap=macro('holdout:'), holdout_macro_auroc=macro('holdout:','auroc'), holdout_macro_bal=macro('holdout:','bal_acc'),
                   all_groups_macro_ap=macro(''), pooled_all=pixel_metrics(yy, pp),
                   pooled_by_split=per_scroll(''))
    if args.baseline:
        # per-tile z-scored intensity baseline (score = -(I-med)/std per tile plane) and highpass
        bres = {}
        for g, entries in man['val_groups'].items():
            scores_i = []; scores_h = []; scores_i_neg = []; scores_h_neg = []; ys = []; vs = []
            for e in entries:
                seg = e['seg']; r0 = e['r']*128; c0 = e['c']*128
                cube = np.asarray(load_mm('cache', seg, man, cache)[e['local_idx']], dtype=np.float32)
                ink, valid = group_valid_label(g, e, man, cache)
                c10 = cube[10]
                # per-tile z-score intensity; sign = brighter-is-ink (prior from training polarity audit: 24/26 training
                # segments have ink brighter than background on the annotation plane); also store inverted sign.
                si = (c10 - c10.mean()) / (c10.std() + 1e-6)
                hp = c10 - 0.5*(cube[8] + cube[12])
                sh = (hp - hp.mean()) / (hp.std() + 1e-6)
                scores_i.append(si[valid]); scores_h.append(sh[valid])
                scores_i_neg.append(-si[valid]); scores_h_neg.append(-sh[valid])
                ys.append(ink[valid]); vs.append(valid.reshape(-1))
            y = np.concatenate(ys)
            bres[g] = dict(intensity=pixel_metrics(y, np.concatenate(scores_i)), highpass=pixel_metrics(y, np.concatenate(scores_h)),
                           intensity_inverted=pixel_metrics(y, np.concatenate(scores_i_neg)), highpass_inverted=pixel_metrics(y, np.concatenate(scores_h_neg)))
            print(f"[baseline] {g}: intensity(brighter=ink) AP={bres[g]['intensity'].get('ap', float('nan')):.4f} AUROC={bres[g]['intensity'].get('auroc', float('nan')):.4f} | inverted-sign AP={bres[g]['intensity_inverted'].get('ap', float('nan')):.4f} AUROC={bres[g]['intensity_inverted'].get('auroc', float('nan')):.4f} | highpass AP={bres[g]['highpass'].get('ap', float('nan')):.4f} AUROC={bres[g]['highpass'].get('auroc', float('nan')):.4f}", flush=True)
        summary['baseline_per_tile_zscore'] = bres
    out.write_text(json.dumps(summary, indent=1))
    print('WROTE', out)
    if args.save_samples:
        try:
            from PIL import Image
            sd = Path(args.save_samples); sd.mkdir(parents=True, exist_ok=True)
            chosens = []
            for g, entries in man['val_groups'].items():
                if not entries: continue
                # pick tile with most label pixels, up to 2 groups
                best_e = None; best_pos = -1
                for e in entries[:80]:
                    ink, valid = group_valid_label(g, e, man, cache)
                    pos = int(ink[valid].sum())
                    if pos > best_pos: best_pos = pos; best_e = e
                if best_e is not None: chosens.append((g, best_e))
            for g, e in chosens[:6]:
                seg = e['seg']; cube = np.asarray(load_mm('cache', seg, man, cache)[e['local_idx']], dtype=np.uint8)
                ink, valid = group_valid_label(g, e, man, cache)
                p = predict_tile(model, cube, torch.device('cuda'), tta=True)
                img = cube[10].astype(np.float32)
                img = (255*(img-img.min())/(img.max()-img.min()+1e-6)).astype(np.uint8)
                lab = (ink.astype(np.uint8)*255)
                pr = (np.clip(p,0,1)*255).astype(np.uint8)
                panel = np.concatenate([np.stack([img]*3,-1), np.stack([lab]*3,-1), np.stack([pr]*3,-1)], axis=1)
                fn = sd / f"{g.replace(':','_')}__r{e['r']}_c{e['c']}.png"
                Image.fromarray(panel).save(fn)
            print('saved samples', len(chosens))
        except Exception as ex:
            print('sample save failed', repr(ex))

if __name__ == '__main__':
    main()
