#!/usr/bin/env python3
"""Evaluate checkpoint ensembles on validation masks (selection), then final TTA on all standard groups and full validation masks."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import train_v2 as T
import final_eval as FE

ROOT = Path('/workspace/ink3d'); LAB = ROOT/'labels'/'planes'; CACHE = ROOT/'cache_v2'; EXTRA = ROOT/'cache_val_extra'

def load_models(run_dir, names, device):
    models = []
    for n in names:
        ck = torch.load(run_dir / n, map_location='cpu', weights_only=False)
        m = T.build_model(ck['model_cfg']).to(device)
        m.load_state_dict(ck['model_state']); m.eval()
        models.append(m)
    return models

def cube_loader(seg, e, man, cache, extra_arrs, extra_map):
    if e.get('extra'):
        arr = extra_arrs[seg]; li = extra_map[seg][(e['r'], e['c'])]
        return np.asarray(arr[li], dtype=np.uint8)
    return np.asarray(FE.load_mm('cache', seg, man, cache)[e['local_idx']], dtype=np.uint8)

@torch.no_grad()
def predict_entries(models, entries, valid_kind, man, cache, extra_arrs, extra_map, tta=False, batch_size=16):
    device = torch.device('cuda')
    probs_list = []
    for bi in range(0, len(entries), batch_size):
        chunk = entries[bi:bi+batch_size]
        xs = []
        for e in chunk:
            cube = cube_loader(e['seg'], e, man, cache, extra_arrs, extra_map)
            xs.append(T.normalize_crop(cube[2:19]))
        x = np.stack(xs)
        acc = None
        views = [(x, ())] if not tta else [(x, ()), (x[:,:,:,::-1], (2,)), (x[:,:,::-1,:], (1,)), (x[:,:,::-1,::-1], (1,2))]
        for m in models:
            for xv, inv_axes in views:
                xt = torch.from_numpy(np.ascontiguousarray(xv)).unsqueeze(1).to(device)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits = m(xt)
                p = torch.sigmoid(logits.float()).cpu().numpy()
                if inv_axes:
                    p = np.flip(p, axis=tuple(a + 1 for a in inv_axes))
                acc = p if acc is None else acc + p
        acc = acc / (len(models) * len(views))
        probs_list.append(acc.reshape(-1))
    probs = np.concatenate(probs_list)
    ys = []; vs = []
    for e in entries:
        seg = e['seg']; r0 = e['r']*128; c0 = e['c']*128
        ink = np.asarray(FE.load_mm('ink', seg, man, cache)[r0:r0+128, c0:c0+128] > 0)
        if valid_kind == 'valmask':
            valid = np.asarray(FE.load_mm('valmask', seg, man, cache)[r0:r0+128, c0:c0+128] > 0)
        else:
            valid = np.asarray(FE.load_mm('mask', seg, man, cache)[r0:r0+128, c0:c0+128] > 0)
        ys.append(ink[valid]); vs.append(valid.reshape(-1))
    y = np.concatenate(ys); probs = probs[np.concatenate(vs)]
    return FE.pixel_metrics(y, probs)

def macro(groups, prefix, key='ap'):
    vals = [m[key] for g, m in groups.items() if g.startswith(prefix) and key in m]
    return float(np.mean(vals)) if vals else float('nan')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--selection-only', action='store_true')
    args = ap.parse_args()
    run = Path(args.run_dir); out = Path(args.out)
    man = json.load(open(CACHE/'manifest.json'))
    extra = json.load(open(ROOT/'val_extra_groups.json')) if (ROOT/'val_extra_groups.json').exists() else {}
    cache = {}
    extra_arrs = {}; extra_map = {}
    for seg, lst in extra.items():
        if lst:
            extra_arrs[seg] = np.memmap(EXTRA/f'{seg}.npy', dtype=np.uint8, mode='r', shape=(len(lst),21,128,128))
            extra_map[seg] = {(e['r'],e['c']): i for i,e in enumerate(lst)}
    avail = []
    for n in ['best_valmask.pt','last.pt']:
        if (run/n).exists(): avail.append(n)
    steps = sorted([p.name for p in run.glob('step-*.pt')])
    avail += steps
    print('available checkpoints:', avail, flush=True)
    if not avail:
        out.write_text(json.dumps(dict(error='no checkpoints')))
        return
    cands = {}
    if 'best_valmask.pt' in avail: cands['best'] = ['best_valmask.pt']
    if 'last.pt' in avail: cands['last'] = ['last.pt']
    if 'best_valmask.pt' in avail and 'last.pt' in avail: cands['best+last'] = ['best_valmask.pt','last.pt']
    if steps:
        cands['steps_all'] = steps
        cands['steps_last2'] = steps[-2:]
        if len(steps) >= 3: cands['steps_last3'] = steps[-3:]
        for s in steps:
            cands['single_'+s.replace('.pt','')] = [s]
    cands['all'] = avail
    # dedupe candidate model lists
    uniq = {}
    for k, v in cands.items():
        key = tuple(v)
        if key not in uniq: uniq[key] = k
    cands = {k: list(key) for key, k in uniq.items()}
    cache_models = {}
    def get_models(names):
        key = tuple(names)
        if key not in cache_models:
            # free previous models to keep memory bounded
            cache_models.clear(); torch.cuda.empty_cache()
            cache_models[key] = load_models(run, names, torch.device('cuda'))
        return cache_models[key]
    # Phase 1: selection on valmask groups only, no TTA
    sel = {}
    for name, names in cands.items():
        t0 = time.time()
        models = get_models(names)
        groups = {}
        for g, entries in man['val_groups'].items():
            if not g.startswith('valmask:'): continue
            groups[g] = predict_entries(models, entries, 'valmask', man, cache, extra_arrs, extra_map, tta=False)
        m_ap = macro(groups, 'valmask:', 'ap'); m_auc = macro(groups, 'valmask:', 'auroc'); m_bal = macro(groups, 'valmask:', 'bal_acc')
        sel[name] = dict(models=names, valmask_macro_ap=m_ap, valmask_macro_auroc=m_auc, valmask_macro_bal=m_bal,
                         groups={g: {k: m.get(k) for k in ('n','pos','ap','auroc','bal_acc','bal_acc_05')} for g,m in groups.items()}, seconds=round(time.time()-t0,1))
        print(f"[ensemble-select] {name} models={names} valmask_AP={m_ap:.4f} AUROC={m_auc:.4f} bal={m_bal:.4f} ({sel[name]['seconds']}s)", flush=True)
    best_name = max(sel, key=lambda k: (sel[k]['valmask_macro_ap'], -len(sel[k]['models'])))
    chosen = sel[best_name]['models']
    print('CHOSEN', best_name, chosen, flush=True)
    (run/'ensemble_selection.json').write_text(json.dumps(dict(chosen_name=best_name, chosen_models=chosen, candidates=sel), indent=1))
    if args.selection_only:
        print('SELECTION ONLY DONE', flush=True)
        return
    # Phase 2: final eval of chosen ensemble with TTA on all standard groups + full valmask
    models = get_models(chosen)
    final_groups = {}
    for g, entries in man['val_groups'].items():
        t0 = time.time()
        vk = 'valmask' if g.startswith('valmask:') else 'mask'
        m = predict_entries(models, entries, vk, man, cache, extra_arrs, extra_map, tta=True)
        m['seconds'] = round(time.time()-t0,1)
        final_groups[g] = m
        print(f"[ensemble-final] {g}: AP={m.get('ap', float('nan')):.4f} AUROC={m.get('auroc', float('nan')):.4f} bal={m.get('bal_acc', float('nan')):.4f} ({m['seconds']}s)", flush=True)
    # full validation masks (append extra background-only tiles)
    full_groups = {}
    for name in ['pherc0139-w016','pherc0814-46527','pherc1667-w029']:
        g = f'valmask:{name}'
        entries = list(man['val_groups'][g])
        for e in extra.get(name, []):
            if e.get('valid'): entries.append(dict(seg=name, r=e['r'], c=e['c'], extra=True))
        m = predict_entries(models, entries, 'valmask', man, cache, extra_arrs, extra_map, tta=True)
        full_groups[g] = m
        print(f"[ensemble-fullval] {g}: n={m.get('n')} pos={m.get('pos')} AP={m.get('ap', float('nan')):.4f} AUROC={m.get('auroc', float('nan')):.4f}", flush=True)
    result = dict(chosen_name=best_name, chosen_models=chosen, tta=True,
                  groups=final_groups,
                  valmask_macro_ap=macro(final_groups,'valmask:'),
                  valmask_macro_auroc=macro(final_groups,'valmask:','auroc'),
                  valmask_macro_bal=macro(final_groups,'valmask:','bal_acc'),
                  holdout_macro_ap=macro(final_groups,'holdout:'),
                  holdout_macro_auroc=macro(final_groups,'holdout:','auroc'),
                  holdout_macro_bal=macro(final_groups,'holdout:','bal_acc'),
                  all_groups_macro_ap=macro(final_groups,''),
                  full_valmask_groups=full_groups,
                  full_valmask_macro_ap=macro(full_groups,'valmask:'),
                  full_valmask_macro_auroc=macro(full_groups,'valmask:','auroc'),
                  full_valmask_macro_bal=macro(full_groups,'valmask:','bal_acc'),
                  selection_summary=sel)
    out.write_text(json.dumps(result, indent=1))
    print('WROTE', out, 'chosen', best_name, 'valmask_AP', result['valmask_macro_ap'], 'holdout_AP', result['holdout_macro_ap'], 'fullval_AP', result['full_valmask_macro_ap'], flush=True)

if __name__ == '__main__':
    main()
