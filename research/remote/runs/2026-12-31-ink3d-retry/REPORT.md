# Ink3D — hybrid 3D-stem + 2D U-Net 9 um ink detector (retry run, final)

Run: `final_adamw_6h` on RunPod RTX A4500 20 GB (`ymh3a3f41on6va`, $0.19/hr, hard stop 15:31 UTC 2026-12-31). Training budget 21,600 s (6 h wall clock). Model selection on the three official validation-mask segments; whole-winding holdouts never trained on.

- Final run: **165288 steps**, **6.00 h**, best valmask checkpoint **step 21000**, selected valmask macro AP **0.7448**.

- Dataset: all 29 official public `ink_9um` representations; 10,697 training tiles from 26 representations across 4 scrolls. Held-out whole windings: `pherc0139-w043` (53 tiles), `pherc1667-w031` (247), `phercparis4-w09` (466). Validation masks: `pherc0139-w016` (19 tiles), `pherc0814-46527` (15), `pherc1667-w029` (26), plus 22 extra background-only tiles for complete validation masks. See `../2026-12-31-ink3d/dataset.md`.

- Training: 21×128×128 uint8 surface cubes (aligned 2.4 um L2 z-pooled 13:97→21; native 9.362 um L0 planes 4:25→21); random 17-of-21 z window, flips/rot90, intensity gain/bias/z-scale/noise + 10% polarity inversion; robust-MAD per 17-slice crop; masked label-smoothed BCE (0.5) + 0.25 soft Dice; AdamW lr 1e-3 cosine with 1,000-step warmup, 2% floor, wd 1e-4; batch 32; scroll quotas 0139/1667/Paris4/0814 = 15/11/5/1; seed 42; 6.32 M params. Best checkpoint selected by valmask macro AP; primary final evaluation is **no TTA**.


## Headline results (pixel-level, complete 128×128 tiles; no TTA; model selection on valmask only)

| model | valmask macro AP | valmask AUROC | valmask bal. acc. | holdout macro AP | holdout AUROC | holdout bal. acc. | all 6 groups macro AP |
|---|---|---|---|---|---|---|---|
| single best checkpoint (step 21,000) — primary | 0.7448 | 0.8602 | 0.7844 | 0.7967 | 0.8813 | 0.8047 | 0.7707 |
| last checkpoint (step 165,000) | 0.6876 | 0.7969 | 0.7367 | 0.7653 | 0.8510 | 0.7931 | 0.7264 |

### Complete validation masks (including 22 background-only tiles outside supervision regions), no TTA

- Single best: macro AP **0.6799**, AUROC **0.8520**, balanced acc **0.7809**.


## Per-group metrics — single best checkpoint (step 21,000), no TTA

| group | n px | pos px | prevalence | pixel AP | AUROC | bal. acc. | bal. acc.@0.5 | mean P(ink) | mean P(no ink) |
|---|---|---|---|---|---|---|---|---|---|
| valmask:pherc0139-w016 | 166028 | 41253 | 0.248 | 0.6403 | 0.8390 | 0.7672 | 0.7216 | 0.605 | 0.363 |
| valmask:pherc0814-46527 | 148727 | 60127 | 0.404 | 0.8381 | 0.8828 | 0.7984 | 0.7778 | 0.599 | 0.339 |
| valmask:pherc1667-w029 | 278055 | 88034 | 0.317 | 0.7562 | 0.8588 | 0.7876 | 0.7876 | 0.604 | 0.353 |
| holdout:pherc0139-w043 | 433168 | 193692 | 0.447 | 0.8622 | 0.8828 | 0.7947 | 0.7897 | 0.672 | 0.384 |
| holdout:pherc1667-w031 | 2621780 | 624019 | 0.238 | 0.7092 | 0.8476 | 0.7779 | 0.7545 | 0.565 | 0.314 |
| holdout:phercparis4-w09 | 5238005 | 1487875 | 0.284 | 0.8186 | 0.9134 | 0.8414 | 0.8412 | 0.685 | 0.347 |
| pooled all evaluated pixels | 8885763 | 2495000 | 0.281 | 0.7893 | 0.8909 | 0.8172 | 0.8139 | — | — |


## Baseline: per-tile z-scored raw intensity and z high-pass (same tiles/pixels)

| group | intensity AP | intensity AUROC | inverted AP | inverted AUROC | high-pass AP | high-pass AUROC | model AP |
|---|---|---|---|---|---|---|---|
| valmask:pherc0139-w016 | 0.2381 | 0.4737 | 0.2528 | 0.5263 | 0.2366 | 0.4724 | 0.6403 |
| valmask:pherc0814-46527 | 0.4353 | 0.5229 | 0.3938 | 0.4771 | 0.4246 | 0.5029 | 0.8381 |
| valmask:pherc1667-w029 | 0.3188 | 0.5036 | 0.3200 | 0.4964 | 0.3201 | 0.5002 | 0.7562 |
| holdout:pherc0139-w043 | 0.4751 | 0.5389 | 0.4262 | 0.4611 | 0.4623 | 0.5136 | 0.8622 |
| holdout:pherc1667-w031 | 0.2481 | 0.5181 | 0.2291 | 0.4819 | 0.2450 | 0.5081 | 0.7092 |
| holdout:phercparis4-w09 | 0.3022 | 0.5189 | 0.2752 | 0.4811 | 0.2963 | 0.4996 | 0.8186 |


## Validation progression during the 6 h run (no-TTA evaluation every 3,000 steps)

| step | elapsed min | train loss | valmask AP | valmask AUROC | holdout AP | holdout AUROC |
|---|---|---|---|---|---|---|
| 0 | 0.0 | — | 0.3254 | 0.5075 | 0.3380 | 0.5134 |
| 3000 | 7.0 | 0.795 | 0.6867 | 0.8027 | 0.7146 | 0.8039 |
| 6000 | 13.5 | 0.781 | 0.7218 | 0.8320 | 0.7592 | 0.8470 |
| 9000 | 20.1 | 0.775 | 0.7227 | 0.8202 | 0.7788 | 0.8577 |
| 12000 | 26.6 | 0.767 | 0.7260 | 0.8403 | 0.7871 | 0.8691 |
| 15000 | 33.1 | 0.764 | 0.6883 | 0.8101 | 0.7900 | 0.8771 |
| 18000 | 39.7 | 0.764 | 0.7325 | 0.8371 | 0.8033 | 0.8839 |
| 21000 | 46.2 | 0.757 | 0.7448 | 0.8602 | 0.7967 | 0.8813 |
| 24000 | 52.7 | 0.757 | 0.7101 | 0.8241 | 0.8135 | 0.8839 |
| 27000 | 59.3 | 0.750 | 0.6766 | 0.8034 | 0.8122 | 0.8841 |
| 30000 | 65.8 | 0.749 | 0.7294 | 0.8141 | 0.8163 | 0.8889 |
| 33000 | 72.3 | 0.747 | 0.7376 | 0.8423 | 0.7963 | 0.8746 |
| 36000 | 78.9 | 0.744 | 0.7447 | 0.8348 | 0.8084 | 0.8832 |
| 39000 | 85.4 | 0.742 | 0.7406 | 0.8433 | 0.8047 | 0.8827 |
| 42000 | 91.9 | 0.733 | 0.7397 | 0.8163 | 0.8052 | 0.8768 |
| 45000 | 98.5 | 0.732 | 0.7165 | 0.8112 | 0.8075 | 0.8789 |
| 48000 | 105.0 | 0.735 | 0.7151 | 0.8394 | 0.8028 | 0.8775 |
| 51000 | 111.5 | 0.729 | 0.7336 | 0.8241 | 0.8019 | 0.8804 |
| 54000 | 118.1 | 0.726 | 0.7242 | 0.8124 | 0.8061 | 0.8783 |
| 57000 | 124.6 | 0.723 | 0.7152 | 0.8106 | 0.8094 | 0.8772 |
| 60000 | 131.1 | 0.723 | 0.6919 | 0.7950 | 0.7969 | 0.8705 |
| 63000 | 137.6 | 0.720 | 0.7139 | 0.7947 | 0.7857 | 0.8672 |
| 66000 | 144.1 | 0.716 | 0.7319 | 0.8136 | 0.7836 | 0.8674 |
| 69000 | 150.7 | 0.715 | 0.7247 | 0.8250 | 0.7869 | 0.8679 |
| 72000 | 157.2 | 0.711 | 0.6762 | 0.7805 | 0.7869 | 0.8549 |
| 75000 | 163.7 | 0.705 | 0.7052 | 0.8107 | 0.7943 | 0.8653 |
| 78000 | 170.2 | 0.709 | 0.7199 | 0.8247 | 0.7961 | 0.8708 |
| 81000 | 176.8 | 0.705 | 0.7010 | 0.8115 | 0.7803 | 0.8606 |
| 84000 | 183.3 | 0.708 | 0.7147 | 0.8198 | 0.7836 | 0.8533 |
| 87000 | 189.8 | 0.703 | 0.7126 | 0.8185 | 0.7863 | 0.8641 |
| 90000 | 196.3 | 0.700 | 0.7167 | 0.8068 | 0.7890 | 0.8611 |
| 93000 | 202.9 | 0.697 | 0.7163 | 0.8238 | 0.7892 | 0.8565 |
| 96000 | 209.4 | 0.699 | 0.7380 | 0.8346 | 0.7860 | 0.8618 |
| 99000 | 215.9 | 0.695 | 0.7147 | 0.8250 | 0.7814 | 0.8541 |
| 102000 | 222.4 | 0.696 | 0.6989 | 0.8016 | 0.7762 | 0.8525 |
| 105000 | 229.0 | 0.692 | 0.7081 | 0.8092 | 0.7838 | 0.8561 |
| 108000 | 235.5 | 0.692 | 0.6967 | 0.8229 | 0.7767 | 0.8552 |
| 111000 | 242.0 | 0.691 | 0.6870 | 0.8104 | 0.7666 | 0.8511 |
| 114000 | 248.5 | 0.690 | 0.6978 | 0.8004 | 0.7800 | 0.8570 |
| 117000 | 255.1 | 0.692 | 0.6917 | 0.8049 | 0.7753 | 0.8510 |
| 120000 | 261.6 | 0.689 | 0.6999 | 0.8057 | 0.7704 | 0.8511 |
| 123000 | 268.1 | 0.687 | 0.7042 | 0.8121 | 0.7732 | 0.8511 |
| 126000 | 274.6 | 0.688 | 0.6839 | 0.7931 | 0.7661 | 0.8503 |
| 129000 | 281.1 | 0.686 | 0.7026 | 0.8145 | 0.7654 | 0.8531 |
| 132000 | 287.6 | 0.687 | 0.6994 | 0.8102 | 0.7539 | 0.8481 |
| 135000 | 294.2 | 0.685 | 0.6999 | 0.8137 | 0.7745 | 0.8534 |
| 138000 | 300.7 | 0.685 | 0.6982 | 0.8073 | 0.7678 | 0.8516 |
| 141000 | 307.2 | 0.684 | 0.6928 | 0.8006 | 0.7676 | 0.8516 |
| 144000 | 313.7 | 0.684 | 0.6932 | 0.8008 | 0.7664 | 0.8495 |
| 147000 | 320.3 | 0.685 | 0.6853 | 0.7979 | 0.7678 | 0.8502 |
| 150000 | 326.8 | 0.685 | 0.6969 | 0.8079 | 0.7642 | 0.8495 |
| 153000 | 333.3 | 0.686 | 0.6890 | 0.8031 | 0.7662 | 0.8509 |
| 156000 | 339.8 | 0.685 | 0.6883 | 0.7998 | 0.7658 | 0.8509 |
| 159000 | 346.3 | 0.684 | 0.6941 | 0.8021 | 0.7643 | 0.8525 |
| 162000 | 352.9 | 0.683 | 0.6911 | 0.8007 | 0.7666 | 0.8517 |
| 165000 | 359.4 | 0.684 | 0.6876 | 0.7969 | 0.7653 | 0.8510 |

![training loss and validation progression](loss_and_metrics.png)


## Checkpoint ensemble selection phase (valmask only, NO TTA; valid)

| candidate | # models | valmask macro AP | valmask AUROC | valmask bal. acc. |
|---|---|---|---|---|
| all **(selected on valmask)** | 7 | 0.7548 | 0.8484 | 0.7675 |
| best+last | 2 | 0.7506 | 0.8597 | 0.7773 |
| best | 1 | 0.7448 | 0.8602 | 0.7844 |
| steps_all | 5 | 0.7422 | 0.8215 | 0.7641 |
| single_step-030000 | 1 | 0.7294 | 0.8141 | 0.7597 |
| single_step-090000 | 1 | 0.7168 | 0.8068 | 0.7593 |
| steps_last3 | 3 | 0.7114 | 0.8117 | 0.7594 |
| steps_last2 | 2 | 0.7015 | 0.8085 | 0.7477 |
| single_step-120000 | 1 | 0.6999 | 0.8057 | 0.7445 |
| single_step-150000 | 1 | 0.6969 | 0.8079 | 0.7498 |
| single_step-060000 | 1 | 0.6919 | 0.7950 | 0.7459 |
| last | 1 | 0.6876 | 0.7970 | 0.7367 |

Ensemble final holdout/TTA evaluation was invalidated by the TTA bug below; no ensemble holdout metric is claimed.


## Cross-scroll test on unseen scroll PHerc0841 w00 (no TTA)

- Protocol: 6 previously frozen crops from `2026-12-30-841-prospective`; 4.68 um surface pooled 2× in XY and 2× in z (planes 11:53) to 9.36 um / 21 slices.

- Pooled: n=393216 pos=42303 AP=0.1336 AUROC=0.5777; crop macro AP=0.1921 AUROC=0.3815.


## Pod auto-close

- Finished 2026-12-31T12:02:00Z; downloaded 49 files (52745001 bytes); own pod still running: **False**; `stardust-10k-test` untouched: **True**.


## Caveats

- This is the retry run after the first run’s artifacts were lost by an auto-close bug; all numbers here are from the retry (RTX A4500 20 GB, 6 h, seed 42).

- TTA/ensemble-TTA JSONs are invalid: TTA views flipped inputs without flipping predictions back before averaging. No-TTA results are reported as primary. The valmask-only ensemble selection phase (no TTA) is valid and showed 0.7548 vs 0.7448 for all-7 average, but its holdout/full evaluation was not rerun; no ensemble gain is claimed.

- Validation AP/AUROC are pixel-level over official label/supervision masks in complete 128×128 tiles; these are public annotations, not independent human transcription. Holdout windings are cross-winding within the same four scrolls; PHerc0841 is the one true unseen-scroll check and it is small (6 crops, 4 tiles each).

- Validation-mask selection favors early checkpoints: valmask AP peaked at step 21k (~0.745) and declined to ~0.688 by step 165k while training loss kept falling (0.84→0.68), indicating overfitting after ~1 h of training. Last checkpoint still has holdout AP 0.765 / AUROC 0.851.

- Cross-scroll PHerc0841 test is negative/weak: pooled AP 0.1336, AUROC 0.5777; crop macro AP 0.1921/AUROC 0.3815; only 3/6 frozen crops contained ink (others 0 positives), and per-crop AUROC ranged 0.085–0.632 (one strongly inverted). This is a domain/preprocessing shift (4.68 um surface pooled to 9.36 um) and/or true cross-scroll failure; Ink3D is not yet shown to generalize to unseen scrolls out of the box.

- Baselines are simple per-tile z-scored intensity / high-pass; no public pretrained models were compared. No letters are read and no unrolling is done here.

