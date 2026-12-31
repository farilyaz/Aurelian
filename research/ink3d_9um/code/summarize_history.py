#!/usr/bin/env python3
import json, sys, csv
from pathlib import Path
run = Path(sys.argv[1])
hist = run / 'history.jsonl'
evals = []; trains = []
for line in hist.read_text().splitlines():
    if not line.strip(): continue
    o = json.loads(line)
    if 'rec' in o and isinstance(o['rec'], dict):
        r = o['rec']
        if 'loss' in r: trains.append(r)
        if 'eval' in r:
            ev = r['eval']
            evals.append(dict(step=r.get('step'), elapsed_s=r.get('elapsed_s'), eval_seconds=r.get('eval_seconds'),
                   valmask_macro_ap=ev.get('valmask_macro_ap'), valmask_macro_auroc=ev.get('valmask_macro_auroc'), valmask_macro_bal=ev.get('valmask_macro_bal'),
                   holdout_macro_ap=ev.get('holdout_macro_ap'), holdout_macro_auroc=ev.get('holdout_macro_auroc'), holdout_macro_bal=ev.get('holdout_macro_bal'),
                   all_macro_ap=ev.get('all_macro_ap'), groups={g: {k: m.get(k) for k in ('n','pos','ap','auroc','bal_acc','bal_thr','bal_acc_05')} for g,m in ev.get('groups',{}).items()}))
    elif 'eval' in o:
        ev = o['eval']
        row = dict(step=o.get('step'), elapsed_s=o.get('elapsed_s'), eval_seconds=o.get('eval_seconds'),
                   valmask_macro_ap=ev.get('valmask_macro_ap'), valmask_macro_auroc=ev.get('valmask_macro_auroc'), valmask_macro_bal=ev.get('valmask_macro_bal'),
                   holdout_macro_ap=ev.get('holdout_macro_ap'), holdout_macro_auroc=ev.get('holdout_macro_auroc'), holdout_macro_bal=ev.get('holdout_macro_bal'),
                   all_macro_ap=ev.get('all_macro_ap'), groups={g: {k: m.get(k) for k in ('n','pos','ap','auroc','bal_acc','bal_thr','bal_acc_05')} for g,m in ev.get('groups',{}).items()})
        evals.append(row)
out = dict(run=str(run), n_eval_points=len(evals), eval_trajectory=evals, n_train_log_points=len(trains), train_log=trains)
if evals:
    with_eval = [e for e in evals if e.get('valmask_macro_ap') is not None]
    if with_eval:
        best = max(with_eval, key=lambda e: e['valmask_macro_ap'])
        out['best_by_valmask_macro_ap'] = best
out_path = run / 'summary.json'
out_path.write_text(json.dumps(out, indent=1))
if evals:
    keys = ['step','elapsed_s','valmask_macro_ap','valmask_macro_auroc','valmask_macro_bal','holdout_macro_ap','holdout_macro_auroc','holdout_macro_bal','all_macro_ap']
    with open(run/'eval_trajectory.csv','w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for e in evals: w.writerow(e)
print('summary written', out_path, 'evals', len(evals))
if evals:
    print('first', {k: evals[0].get(k) for k in keys})
    print('last ', {k: evals[-1].get(k) for k in keys})
    print('best ', {k: out.get('best_by_valmask_macro_ap',{}).get(k) for k in keys})
