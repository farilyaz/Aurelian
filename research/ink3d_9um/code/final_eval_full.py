#!/usr/bin/env python3
"""Evaluate best checkpoint on the COMPLETE validation masks, including background-only tiles outside supervision regions."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import train_v2 as T
import final_eval as FE

ROOT = Path('/workspace/ink3d'); LAB = ROOT/'labels'/'planes'; CACHE = ROOT/'cache_v2'; EXTRA = ROOT/'cache_val_extra'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tta', action='store_true')
    args = ap.parse_args()
    man = json.load(open(CACHE/'manifest.json'))
    extra = json.load(open(ROOT/'val_extra_groups.json'))
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = T.build_model(ck['model_cfg']).cuda(); model.load_state_dict(ck['model_state']); model.eval()
    print('loaded', args.ckpt, 'step', ck.get('step'))
    cache = {}
    results = {}
    for name in ['pherc0139-w016','pherc0814-46527','pherc1667-w029']:
        g = f'valmask:{name}'
        entries = list(man['val_groups'][g])
        ex = [e for e in extra.get(name, []) if e.get('valid')]
        for e in ex:
            entries.append(dict(seg=name, r=e['r'], c=e['c'], local_idx=None, extra=True))
        t0 = time.time()
        probs_list = []
        for e in entries:
            if e.get('extra'):
                # find index in extra manifest order
                continue
        # load extra array mapping by (r,c)
        ex_arr = None
        ex_rcs = [ (e['r'],e['c']) for e in extra.get(name, []) if e.get('valid') ]
        if ex_rcs:
            ex_arr = np.memmap(EXTRA/f'{name}.npy', dtype=np.uint8, mode='r', shape=(len(extra.get(name, [])),21,128,128))
        for e in entries:
            if e.get('extra'):
                li = ex_rcs.index((e['r'], e['c']))
                cube = np.asarray(ex_arr[li], dtype=np.uint8)
            else:
                cube = np.asarray(FE.load_mm('cache', name, man, cache)[e['local_idx']], dtype=np.uint8)
            x = T.normalize_crop(cube[2:19])
            views = [x] if not args.tta else [x, x[:,:,::-1], x[:,::-1,:], x[:,::-1,::-1]]
            xt = torch.from_numpy(np.ascontiguousarray(np.stack(views))).unsqueeze(1).cuda()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(xt)
            p = torch.sigmoid(logits.float()).detach().cpu().numpy().mean(axis=0)
            probs_list.append(p.reshape(-1))
        probs = np.concatenate(probs_list)
        ys = []; vs = []
        valmm = FE.load_mm('valmask', name, man, cache)
        inkmm = FE.load_mm('ink', name, man, cache)
        for e in entries:
            r0 = e['r']*128; c0 = e['c']*128
            ink = np.asarray(inkmm[r0:r0+128, c0:c0+128] > 0)
            valid = np.asarray(valmm[r0:r0+128, c0:c0+128] > 0)
            ys.append(ink[valid]); vs.append(valid.reshape(-1))
        y = np.concatenate(ys); probs = probs[np.concatenate(vs)]
        m = FE.pixel_metrics(y, probs); m['seconds'] = round(time.time()-t0,1)
        results[g] = m
        print(f"[full-valmask] {g}: n={m['n']} pos={m['pos']} prev={m.get('prevalence', float('nan')):.3f} AP={m.get('ap', float('nan')):.4f} AUROC={m.get('auroc', float('nan')):.4f} bal={m.get('bal_acc', float('nan')):.4f} bal05={m.get('bal_acc_05', float('nan')):.4f} ({m['seconds']}s)", flush=True)
    aps = [m['ap'] for m in results.values() if 'ap' in m]
    aucs = [m['auroc'] for m in results.values() if 'auroc' in m]
    bals = [m['bal_acc'] for m in results.values() if 'bal_acc' in m]
    summary = dict(ckpt=args.ckpt, step=ck.get('step'), tta=args.tta, groups=results,
                   valmask_full_macro_ap=float(np.mean(aps)), valmask_full_macro_auroc=float(np.mean(aucs)), valmask_full_macro_bal=float(np.mean(bals)))
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print('WROTE', args.out, 'macro_ap', summary['valmask_full_macro_ap'])

if __name__ == '__main__':
    main()
