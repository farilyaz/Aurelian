#!/usr/bin/env python3
import json, sys, math
from pathlib import Path
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home()/'Documents/ChatGPT/HerculaneumScrolls/submission/remote/runs/2026-12-31-ink3d-retry'
RUN = BASE/'runs'/'final_adamw_6h'
if not RUN.exists(): RUN = BASE/'final_adamw_6h'
def load(p, default=None):
    p=Path(p)
    if not p.exists(): return default
    try: return json.loads(p.read_text())
    except Exception: return default
def f(x,n=4):
    if x is None: return '—'
    if isinstance(x,float): return '—' if math.isnan(x) else f'{x:.{n}f}'
    return str(x)
best=load(RUN/'final_eval_best_notta.json',{})
last=load(RUN/'final_eval_last_tta.json',{})
full=load(RUN/'final_eval_full_notta.json',{})
best_tta=load(RUN/'final_eval_best_tta.json',{})  # only for baseline table (baseline independent of TTA bug)
ens_sel=load(RUN/'ensemble_selection.json',{})
fm=load(RUN/'final_metrics.json',{})
summary=load(RUN/'summary.json',{})
auto=load(BASE/'auto_close_status.json',{})
ph=load(RUN/'ph0841_cross_scroll.json',{})
L=[]
L.append('# Ink3D — hybrid 3D-stem + 2D U-Net 9 um ink detector (retry run, final)\n')
L.append('Run: `final_adamw_6h` on RunPod RTX A4500 20 GB (`ymh3a3f41on6va`, $0.19/hr, hard stop 15:31 UTC 2026-12-31). Training budget 21,600 s (6 h wall clock). Model selection on the three official validation-mask segments; whole-winding holdouts never trained on.\n')
if fm:
    L.append(f"- Final run: **{fm.get('total_steps')} steps**, **{fm.get('total_elapsed_s',0)/3600:.2f} h**, best valmask checkpoint **step {fm.get('best_step')}**, selected valmask macro AP **{f(fm.get('best_valmask_ap'))}**.\n")
L.append('- Dataset: all 29 official public `ink_9um` representations; 10,697 training tiles from 26 representations across 4 scrolls. Held-out whole windings: `pherc0139-w043` (53 tiles), `pherc1667-w031` (247), `phercparis4-w09` (466). Validation masks: `pherc0139-w016` (19 tiles), `pherc0814-46527` (15), `pherc1667-w029` (26), plus 22 extra background-only tiles for complete validation masks. See `../2026-12-31-ink3d/dataset.md`.\n')
L.append('- Training: 21×128×128 uint8 surface cubes (aligned 2.4 um L2 z-pooled 13:97→21; native 9.362 um L0 planes 4:25→21); random 17-of-21 z window, flips/rot90, intensity gain/bias/z-scale/noise + 10% polarity inversion; robust-MAD per 17-slice crop; masked label-smoothed BCE (0.5) + 0.25 soft Dice; AdamW lr 1e-3 cosine with 1,000-step warmup, 2% floor, wd 1e-4; batch 32; scroll quotas 0139/1667/Paris4/0814 = 15/11/5/1; seed 42; 6.32 M params. Best checkpoint selected by valmask macro AP; primary final evaluation is **no TTA**.\n')
L.append('\n## Headline results (pixel-level, complete 128×128 tiles; no TTA; model selection on valmask only)\n')
L.append('| model | valmask macro AP | valmask AUROC | valmask bal. acc. | holdout macro AP | holdout AUROC | holdout bal. acc. | all 6 groups macro AP |')
L.append('|---|---|---|---|---|---|---|---|')
for name,d in [('single best checkpoint (step 21,000) — primary',best),('last checkpoint (step 165,000)',last)]:
    if d:
        L.append(f"| {name} | {f(d.get('valmask_macro_ap'))} | {f(d.get('valmask_macro_auroc'))} | {f(d.get('valmask_macro_bal'))} | {f(d.get('holdout_macro_ap'))} | {f(d.get('holdout_macro_auroc'))} | {f(d.get('holdout_macro_bal'))} | {f(d.get('all_groups_macro_ap'))} |")
L.append('')
if full:
    L.append('### Complete validation masks (including 22 background-only tiles outside supervision regions), no TTA\n')
    L.append(f"- Single best: macro AP **{f(full.get('valmask_full_macro_ap'))}**, AUROC **{f(full.get('valmask_full_macro_auroc'))}**, balanced acc **{f(full.get('valmask_full_macro_bal'))}**.\n")
if best and best.get('groups'):
    L.append('\n## Per-group metrics — single best checkpoint (step 21,000), no TTA\n')
    L.append('| group | n px | pos px | prevalence | pixel AP | AUROC | bal. acc. | bal. acc.@0.5 | mean P(ink) | mean P(no ink) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for g in sorted(best['groups'], key=lambda g:(0 if g.startswith('valmask') else 1,g)):
        m=best['groups'][g]
        L.append(f"| {g} | {m.get('n')} | {m.get('pos')} | {f(m.get('prevalence'),3)} | {f(m.get('ap'))} | {f(m.get('auroc'))} | {f(m.get('bal_acc'))} | {f(m.get('bal_acc_05'))} | {f(m.get('mean_prob_pos'),3)} | {f(m.get('mean_prob_neg'),3)} |")
    pa=best.get('pooled_all')
    if pa:
        L.append(f"| pooled all evaluated pixels | {pa.get('n')} | {pa.get('pos')} | {f(pa.get('prevalence'),3)} | {f(pa.get('ap'))} | {f(pa.get('auroc'))} | {f(pa.get('bal_acc'))} | {f(pa.get('bal_acc_05'))} | — | — |")
    L.append('')
if best_tta and best_tta.get('baseline_per_tile_zscore'):
    L.append('\n## Baseline: per-tile z-scored raw intensity and z high-pass (same tiles/pixels)\n')
    L.append('| group | intensity AP | intensity AUROC | inverted AP | inverted AUROC | high-pass AP | high-pass AUROC | model AP |')
    L.append('|---|---|---|---|---|---|---|---|')
    for g in sorted(best_tta['baseline_per_tile_zscore'], key=lambda g:(0 if g.startswith('valmask') else 1,g)):
        b=best_tta['baseline_per_tile_zscore'][g]; bi=b.get('intensity',{}); bn=b.get('intensity_inverted',{}); bh=b.get('highpass',{})
        model_ap=best['groups'][g].get('ap') if best and g in best.get('groups',{}) else None
        L.append(f"| {g} | {f(bi.get('ap'))} | {f(bi.get('auroc'))} | {f(bn.get('ap'))} | {f(bn.get('auroc'))} | {f(bh.get('ap'))} | {f(bh.get('auroc'))} | {f(model_ap)} |")
    L.append('')
if summary and summary.get('eval_trajectory'):
    traj=summary['eval_trajectory']
    L.append('\n## Validation progression during the 6 h run (no-TTA evaluation every 3,000 steps)\n')
    L.append('| step | elapsed min | train loss | valmask AP | valmask AUROC | holdout AP | holdout AUROC |')
    L.append('|---|---|---|---|---|---|---|')
    trains=summary.get('train_log',[])
    def loss_at(step):
        # nearest train log <= step
        cand=[t for t in trains if t.get('step',0)<=step]
        return cand[-1].get('loss') if cand else None
    step=max(1,len(traj)//45)
    shown=traj[::step]
    if traj and (len(traj)-1)%step!=0: shown=shown+[traj[-1]]
    for e in shown:
        L.append(f"| {e.get('step')} | {f((e.get('elapsed_s') or 0)/60,1)} | {f(loss_at(e.get('step',0)),3)} | {f(e.get('valmask_macro_ap'))} | {f(e.get('valmask_macro_auroc'))} | {f(e.get('holdout_macro_ap'))} | {f(e.get('holdout_macro_auroc'))} |")
    L.append('\n![training loss and validation progression](loss_and_metrics.png)\n')
if ens_sel and ens_sel.get('candidates'):
    L.append('\n## Checkpoint ensemble selection phase (valmask only, NO TTA; valid)\n')
    L.append('| candidate | # models | valmask macro AP | valmask AUROC | valmask bal. acc. |')
    L.append('|---|---|---|---|---|')
    for name in sorted(ens_sel['candidates'], key=lambda k:-ens_sel['candidates'][k].get('valmask_macro_ap',-1)):
        c=ens_sel['candidates'][name]
        mark=' **(selected on valmask)**' if name==ens_sel.get('chosen_name') else ''
        L.append(f"| {name}{mark} | {len(c.get('models',[]))} | {f(c.get('valmask_macro_ap'))} | {f(c.get('valmask_macro_auroc'))} | {f(c.get('valmask_macro_bal'))} |")
    L.append('\nEnsemble final holdout/TTA evaluation was invalidated by the TTA bug below; no ensemble holdout metric is claimed.\n')
if ph:
    L.append('\n## Cross-scroll test on unseen scroll PHerc0841 w00 (no TTA)\n')
    L.append(f"- Protocol: 6 previously frozen crops from `2026-12-30-841-prospective`; 4.68 um surface pooled 2× in XY and 2× in z (planes 11:53) to 9.36 um / 21 slices.\n")
    pp = ph.get('pooled', {})
    L.append("- Pooled: n=%s pos=%s AP=%s AUROC=%s; crop macro AP=%s AUROC=%s.\n" % (pp.get('n'), pp.get('pos'), f(pp.get('ap')), f(pp.get('auroc')), f(ph.get('crop_macro_ap')), f(ph.get('crop_macro_auroc'))))
if auto:
    L.append('\n## Pod auto-close\n')
    L.append(f"- Finished {auto.get('finished_utc')}; downloaded {auto.get('downloaded_files')} files ({auto.get('downloaded_bytes')} bytes); own pod still running: **{auto.get('own_pod_still_running')}**; `stardust-10k-test` untouched: **{auto.get('stardust_untouched')}**.\n")
L.append('\n## Caveats\n')
L.append('- This is the retry run after the first run’s artifacts were lost by an auto-close bug; all numbers here are from the retry (RTX A4500 20 GB, 6 h, seed 42).\n')
L.append('- TTA/ensemble-TTA JSONs are invalid: TTA views flipped inputs without flipping predictions back before averaging. No-TTA results are reported as primary. The valmask-only ensemble selection phase (no TTA) is valid and showed 0.7548 vs 0.7448 for all-7 average, but its holdout/full evaluation was not rerun; no ensemble gain is claimed.\n')
L.append('- Validation AP/AUROC are pixel-level over official label/supervision masks in complete 128×128 tiles; these are public annotations, not independent human transcription. Holdout windings are cross-winding within the same four scrolls; PHerc0841 is the one true unseen-scroll check and it is small (6 crops, 4 tiles each).\n')
L.append('- Validation-mask selection favors early checkpoints: valmask AP peaked at step 21k (~0.745) and declined to ~0.688 by step 165k while training loss kept falling (0.84→0.68), indicating overfitting after ~1 h of training. Last checkpoint still has holdout AP 0.765 / AUROC 0.851.\n')
L.append('- Cross-scroll PHerc0841 test is negative/weak: pooled AP 0.1336, AUROC 0.5777; crop macro AP 0.1921/AUROC 0.3815; only 3/6 frozen crops contained ink (others 0 positives), and per-crop AUROC ranged 0.085–0.632 (one strongly inverted). This is a domain/preprocessing shift (4.68 um surface pooled to 9.36 um) and/or true cross-scroll failure; Ink3D is not yet shown to generalize to unseen scrolls out of the box.\n')
L.append('- Baselines are simple per-tile z-scored intensity / high-pass; no public pretrained models were compared. No letters are read and no unrolling is done here.\n')
(BASE/'REPORT.md').write_text('\n'.join(L)+'\n')
print('wrote', BASE/'REPORT.md')
