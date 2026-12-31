#!/usr/bin/env python3
"""Plot training loss and validation progression from history.jsonl."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_BASE = Path.home()/'Documents/ChatGPT/HerculaneumScrolls/submission/remote/runs/2026-12-31-ink3d'
if len(sys.argv) > 1:
    run = Path(sys.argv[1])
else:
    cand = [DEFAULT_BASE/'runs'/'final_adamw_6h', DEFAULT_BASE/'final_adamw_6h']
    run = next((c for c in cand if (c/'history.jsonl').exists() or (c/'log.txt').exists()), cand[0])
hist = run/'history.jsonl'
if not hist.exists():
    for alt in [run/'logs'/'history.jsonl', run.parent.parent/'logs'/'train_stdout.log']:
        if alt.exists(): hist = alt; break
trains = []; evals = []
for line in hist.read_text().splitlines():
    if not line.strip(): continue
    o = json.loads(line)
    if 'rec' in o and isinstance(o['rec'], dict):
        r = o['rec']
        if 'loss' in r: trains.append(r)
        if 'eval' in r:
            ev = r['eval']
            evals.append(dict(step=r['step'], elapsed_s=r.get('elapsed_s',0), **ev))
    elif 'eval' in o:
        ev = o['eval']
        evals.append(dict(step=o.get('step',0), elapsed_s=o.get('elapsed_s',0), **ev))
# dedupe evals by step keep first
seen=set(); ev2=[]
for e in evals:
    if e['step'] in seen: continue
    seen.add(e['step']); ev2.append(e)
evals=ev2
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
if trains:
    tmin = [r['elapsed_s']/60 for r in trains]
    axes[0].plot(tmin, [r['loss'] for r in trains], label='total loss', lw=1.6)
    axes[0].plot(tmin, [r['bce'] for r in trains], label='BCE (smoothing 0.5)', lw=1.2)
    axes[0].plot(tmin, [r['dice'] for r in trains], label='soft Dice', lw=1.2)
    axes[0].set_xlabel('elapsed minutes'); axes[0].set_ylabel('loss')
    axes[0].set_title('Training loss'); axes[0].grid(alpha=0.3); axes[0].legend()
if evals:
    emin = [e['elapsed_s']/60 for e in evals]
    axes[1].plot(emin, [e.get('valmask_macro_ap') for e in evals], marker='o', ms=3, label='valmask macro AP')
    axes[1].plot(emin, [e.get('holdout_macro_ap') for e in evals], marker='o', ms=3, label='held-out windings macro AP')
    axes[1].set_xlabel('elapsed minutes'); axes[1].set_ylabel('pixel average precision')
    axes[1].set_title('Validation AP (model selection on valmask)'); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[2].plot(emin, [e.get('valmask_macro_auroc') for e in evals], marker='o', ms=3, label='valmask AUROC')
    axes[2].plot(emin, [e.get('holdout_macro_auroc') for e in evals], marker='o', ms=3, label='holdout AUROC')
    axes[2].plot(emin, [e.get('valmask_macro_bal') for e in evals], marker='o', ms=3, ls='--', label='valmask bal acc')
    axes[2].plot(emin, [e.get('holdout_macro_bal') for e in evals], marker='o', ms=3, ls='--', label='holdout bal acc')
    axes[2].set_xlabel('elapsed minutes'); axes[2].set_ylabel('score')
    axes[2].set_title('Validation AUROC / balanced accuracy'); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
best = max([e for e in evals if e.get('valmask_macro_ap') is not None], key=lambda e: e['valmask_macro_ap'], default=None)
if best:
    for ax in axes[1:]:
        ax.axvline(best['elapsed_s']/60, color='gray', ls=':', lw=1)
        ax.annotate(f"best step {best['step']}\nAP {best['valmask_macro_ap']:.3f}", xy=(best['elapsed_s']/60, best['valmask_macro_ap'] if ax is axes[1] else 0.5), fontsize=8, color='gray')
plt.suptitle('Hybrid 3D-stem + 2D U-Net ink detector — training progression (6 h run)', y=1.0)
plt.tight_layout()
out = run/'loss_and_metrics.png'
plt.savefig(out, dpi=140, bbox_inches='tight')
print('saved', out, 'train points', len(trains), 'eval points', len(evals))
