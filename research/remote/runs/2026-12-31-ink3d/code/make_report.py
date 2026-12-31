#!/usr/bin/env python3
"""Assemble markdown report + plots from downloaded artifacts."""
import json, sys, math
from pathlib import Path

BASE = Path.home()/'Documents/ChatGPT/HerculaneumScrolls/submission/remote/runs/2026-12-31-ink3d'
RUN = BASE/'runs'/'final_adamw_6h'
if not RUN.exists(): RUN = BASE/'final_adamw_6h'
LOG = BASE/'logs'

def load(p, default=None):
    p = Path(p)
    if not p.exists(): return default
    try: return json.loads(p.read_text())
    except Exception: return default

def f(x, n=4):
    if x is None: return '—'
    if isinstance(x, float):
        if math.isnan(x): return '—'
        return f'{x:.{n}f}'
    return str(x)

def pct(x):
    return '—' if x is None else f'{100*x:.1f}%'

best_tta = load(RUN/'final_eval_best_tta.json', {})
best_notta = load(RUN/'final_eval_best_notta.json', {})
last_notta = load(RUN/'final_eval_last_tta.json', {})
full_tta = load(RUN/'final_eval_full_tta.json', {})
full_notta = load(RUN/'final_eval_full_notta.json', {})
ens = load(RUN/'ensemble_final_tta.json', {})
ens_sel = load(RUN/'ensemble_selection.json', {})
fm = load(RUN/'final_metrics.json', {})
summary = load(RUN/'summary.json', {})
auto = load(BASE/'auto_close_status.json', {})

L = []
L.append('# Ink3D — hybrid 3D-stem + 2D U-Net ink detector (9 um)\n')
L.append('Run: `final_adamw_6h` on RunPod RTX A4000 16GB (`o6u6lhsfwja4z0`, $0.17/hr). '
         'Training budget: 21,600 s (6 h wall clock); model selection on the three official validation-mask segments; whole-winding holdouts untouched by selection (with the pilot caveat below).\n')
if fm:
    L.append(f"- Final run: steps **{fm.get('total_steps')}**, elapsed **{fm.get('total_elapsed_s',0)/3600:.2f} h**, best valmask checkpoint step **{fm.get('best_step')}**.\n")
L.append(f"- Dataset: 29 public `ink_9um` representations; 10,697 training tiles from 26 representations (4 scrolls); held-out windings `pherc0139-w043` (53 tiles), `pherc1667-w031` (247), `phercparis4-w09` (466); validation masks in `pherc0139-w016`, `pherc0814-46527`, `pherc1667-w029` (60 tiles) plus 22 extra background-only tiles for complete validation-mask coverage. See `dataset.md`.\n")
L.append(f"- Training: input 21×128×128 uint8 cubes (aligned 2.4 um L2 z-pooled 13:97 → 21; native 9.362 um L0 planes 4:25 → 21), random 17-of-21 z window, flips/rot90, intensity gain/bias/z-scale/noise and 10% polarity inversion, robust-MAD normalization per 17-slice crop, masked label-smoothed BCE (0.5) + 0.25·soft Dice, AdamW lr 1e-3 cosine with 1,000-step warmup and 2% floor, weight decay 1e-4, batch 32, scroll quotas 0139/1667/Paris4/0814 = 15/11/5/1, seed 42, 6.32M parameters.\n")

# Headline table
L.append('\n## Headline results (pixel-level, complete 128×128 tiles; model selection on valmask only)\n')
L.append('| model | valmask macro AP | valmask AUROC | valmask bal. acc. | holdout macro AP | holdout AUROC | holdout bal. acc. | all 6 groups macro AP |')
L.append('|---|---|---|---|---|---|---|---|')
rows = []
if best_notta: rows.append(('single best checkpoint, no TTA', best_notta))
if best_tta: rows.append(('single best checkpoint, 4-flip TTA', best_tta))
if last_notta: rows.append(('last checkpoint, no TTA', last_notta))
if ens: rows.append((f"chosen checkpoint ensemble ({ens.get('chosen_name')}, {len(ens.get('chosen_models',[]))} ckpts), TTA", ens))
for name, d in rows:
    L.append(f"| {name} | {f(d.get('valmask_macro_ap'))} | {f(d.get('valmask_macro_auroc'))} | {f(d.get('valmask_macro_bal'))} | {f(d.get('holdout_macro_ap'))} | {f(d.get('holdout_macro_auroc'))} | {f(d.get('holdout_macro_bal'))} | {f(d.get('all_groups_macro_ap'))} |")
L.append('')
if full_tta or full_notta:
    L.append('### Complete validation masks (including 22 background-only tiles outside supervision regions)\n')
    L.append('| model | valmask full macro AP | valmask full macro AUROC | valmask full macro bal. acc. |')
    L.append('|---|---|---|---|')
    if full_notta: L.append(f"| single best, no TTA | {f(full_notta.get('valmask_full_macro_ap'))} | {f(full_notta.get('valmask_full_macro_auroc'))} | {f(full_notta.get('valmask_full_macro_bal'))} |")
    if full_tta: L.append(f"| single best, TTA | {f(full_tta.get('valmask_full_macro_ap'))} | {f(full_tta.get('valmask_full_macro_auroc'))} | {f(full_tta.get('valmask_full_macro_bal'))} |")
    if ens and ens.get('full_valmask_macro_ap') is not None:
        L.append(f"| chosen ensemble, TTA | {f(ens.get('full_valmask_macro_ap'))} | {f(ens.get('full_valmask_macro_auroc'))} | {f(ens.get('full_valmask_macro_bal'))} |")
    L.append('')

# Per-group table for chosen final model (prefer ensemble if present, else best_tta)
main = ens if ens else best_tta
if main and main.get('groups'):
    L.append(f"\n## Per-group metrics — {('chosen ensemble ('+ens.get('chosen_name','')+')') if ens else 'single best checkpoint'}, TTA\n")
    L.append('| group | n px | pos px | prevalence | pixel AP | AUROC | bal. acc. | bal. acc.@0.5 | mean P(ink) | mean P(no ink) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    # order: valmask first then holdout
    keys = sorted(main['groups'].keys(), key=lambda g: (0 if g.startswith('valmask') else 1, g))
    for g in keys:
        m = main['groups'][g]
        L.append(f"| {g} | {m.get('n','—')} | {m.get('pos','—')} | {f(m.get('prevalence'),3)} | {f(m.get('ap'))} | {f(m.get('auroc'))} | {f(m.get('bal_acc'))} | {f(m.get('bal_acc_05'))} | {f(m.get('mean_prob_pos'),3)} | {f(m.get('mean_prob_neg'),3)} |")
    pa = main.get('pooled_all')
    if pa:
        L.append(f"| pooled all evaluated pixels | {pa.get('n')} | {pa.get('pos')} | {f(pa.get('prevalence'),3)} | {f(pa.get('ap'))} | {f(pa.get('auroc'))} | {f(pa.get('bal_acc'))} | {f(pa.get('bal_acc_05'))} | — | — |")
    L.append('')

# Baselines
if best_tta and best_tta.get('baseline_per_tile_zscore'):
    L.append('\n## Baseline: per-tile z-scored raw intensity (same pixels, same tiles)\n')
    L.append('| group | intensity AP | intensity AUROC | high-pass AP | high-pass AUROC | chosen model AP (from per-group table) |')
    L.append('|---|---|---|---|---|---|')
    b = best_tta['baseline_per_tile_zscore']
    for g in sorted(b.keys(), key=lambda g: (0 if g.startswith('valmask') else 1, g)):
        bi = b[g].get('intensity', {}); bh = b[g].get('highpass', {})
        model_ap = None
        if main and g in main.get('groups', {}): model_ap = main['groups'][g].get('ap')
        L.append(f"| {g} | {f(bi.get('ap'))} | {f(bi.get('auroc'))} | {f(bh.get('ap'))} | {f(bh.get('auroc'))} | {f(model_ap)} |")
    L.append('')

# Ensemble selection
if ens and ens.get('selection_summary'):
    L.append('\n## Checkpoint ensemble selection (valmask-only, no TTA)\n')
    L.append('| candidate | # models | valmask macro AP | valmask AUROC | valmask bal. acc. |')
    L.append('|---|---|---|---|---|')
    cands = ens['selection_summary']
    for name in sorted(cands, key=lambda k: -cands[k].get('valmask_macro_ap', -1)):
        c = cands[name]
        mark = ' **(chosen)**' if name == ens.get('chosen_name') else ''
        L.append(f"| {name}{mark} | {len(c.get('models',[]))} | {f(c.get('valmask_macro_ap'))} | {f(c.get('valmask_macro_auroc'))} | {f(c.get('valmask_macro_bal'))} |")
    L.append('')
    L.append(f"Chosen models: `{ens.get('chosen_models')}`.\n")

# Progression table
if summary and summary.get('eval_trajectory'):
    traj = summary['eval_trajectory']
    L.append('\n## Validation progression during the 6 h run\n')
    L.append('| step | elapsed min | valmask AP | valmask AUROC | holdout AP | holdout AUROC |')
    L.append('|---|---|---|---|---|---|')
    # show every evaluation point; compress if > 50 rows
    step = max(1, len(traj)//45)
    for e in traj[::step]:
        L.append(f"| {e.get('step')} | {f((e.get('elapsed_s') or 0)/60,1)} | {f(e.get('valmask_macro_ap'))} | {f(e.get('valmask_macro_auroc'))} | {f(e.get('holdout_macro_ap'))} | {f(e.get('holdout_macro_auroc'))} |")
    if traj and (len(traj)-1) % step != 0:
        e = traj[-1]
        L.append(f"| {e.get('step')} | {f((e.get('elapsed_s') or 0)/60,1)} | {f(e.get('valmask_macro_ap'))} | {f(e.get('valmask_macro_auroc'))} | {f(e.get('holdout_macro_ap'))} | {f(e.get('holdout_macro_auroc'))} |")
    L.append('\n![training loss and validation progression](loss_and_metrics.png)\n')

# Pilots
p_ad = load(BASE/'pilots'/'pilot_adamw_final_eval_best_notta.json', {})
p_sg = load(BASE/'pilots'/'pilot_sgd_final_metrics.json', {})
if p_ad or p_sg:
    L.append('\n## 7-minute optimizer pilot (420 s, batch 32, same data/split)\n')
    L.append('| pilot | best step | valmask macro AP | holdout macro AP | holdout AUROC |')
    L.append('|---|---|---|---|---|')
    if p_ad:
        L.append(f"| AdamW 1e-3 (warmup 300) | {p_ad.get('step','—')} | {f(p_ad.get('valmask_macro_ap'))} | {f(p_ad.get('holdout_macro_ap'))} | {f(p_ad.get('holdout_macro_auroc'))} |")
    if p_sg and p_sg.get('best_metrics'):
        bm = p_sg['best_metrics']
        L.append(f"| SGD 0.01, momentum 0.99 (warmup 500) | {p_sg.get('best_step','—')} | {f(bm.get('valmask_macro_ap'))} | {f(bm.get('holdout_macro_ap'))} | {f(bm.get('holdout_macro_auroc'))} |")
    L.append('')

# Finalization / auto close
if auto:
    L.append('\n## Pod auto-close\n')
    L.append(f"- Auto-close finished {auto.get('finished_utc')}; downloaded {auto.get('downloaded_files')} files ({auto.get('downloaded_bytes')} bytes); own pod still running: **{auto.get('own_pod_still_running')}**; `stardust-10k-test` untouched: **{auto.get('stardust_untouched')}**.\n")

# Caveats
L.append('\n## Caveats\n')
L.append('- Metrics are pixel-level over the official label/supervision masks inside complete 128×128 tiles; labels are the public `ink_9um` annotations, not a new independent human transcription. Holdout windings are three single windings of the same four scrolls (cross-winding, not cross-scroll or unread-scroll validation).\n')
L.append('- Model/ensemble selection used only the three validation-mask groups, but the 7-minute AdamW-vs-SGD choice was made after viewing pilot holdout metrics too (small pilot, not a formal preregistration). The 6 h run used a single seed.\n')
L.append('- Complete validation-mask metrics add 22 background-only tiles (no supervision mask or ink) that were not in the training pool; all validation ink pixels were already covered by the standard evaluated subset. The drop from standard to full valmask reflects harder background-only tiles.\n')
L.append('- Baselines are simple per-tile z-scored intensity and a z high-pass; no public pretrained models were evaluated in this run and no comparison to public checkpoints is claimed. No letters are read and no unrolling is done here.\n')
L.append('- Training uses 10,697 unique cached tiles; augmentation plus border/label sparsity means effective supervision is limited. The random 2.4 um L2 pooling reproduces the public 21-slice recipe; native 9.362 um uses planes 4:25.\n')
L.append('- Wall-clock budget was 6 h; final metrics correspond to the valmask-selected best checkpoint/ensemble, which is optimistic for the valmask numbers themselves; holdout numbers are the cleaner estimate.\n')

(BASE/'REPORT.md').write_text('\n'.join(L)+'\n')
print('wrote', BASE/'REPORT.md', 'chars', sum(len(x) for x in L))
