# Ink3D training/evaluation dataset

Labels: official public 9 um label/mask zarrs under `hf://buckets/scrollprize/datasets/ink_9um/labels/` (all 29 representations). Surface inputs: public Vesuvius Challenge open-data S3 surface volumes (aligned 2.399/2.4 um level 2 pooled 4x in z over source planes 13:97 to 21 slices; native 9.362 um level 0 planes 4:25 to 21 slices). All tiles are complete 128x128 grid cells; 21-slice cube stored as uint8, labels/masks taken at annotation plane (aligned plane 10 of 21, native plane 14 of native 28 -> index 10 of the centred 21).

Splits: whole windings `pherc0139-w043`, `pherc1667-w031`, `phercparis4-w09` are held-out test segments (never in training). The three official validation-mask segments exclude their validation-mask pixels from training loss and are used for model selection. No other pixels/segments are excluded from training.

## Split summary (complete 128x128 tiles)

| scroll | representations | train tiles | holdout tiles | valmask tiles | valmask pixels (full/evaluated) |
|---|---|---|---|---|---|
| 0139 | 14 | 1291 | 53 | 19 | 178146/166028 |
| 1667 | 6 | 2299 | 247 | 26 | 382353/278055 |
| Paris4 | 8 | 7068 | 466 | 0 | 0/0 |
| 0814 | 1 | 39 | 0 | 15 | 161051/148727 |

Note: `valmask tiles` counts tiles containing at least one validation-mask pixel inside complete tiles that also contain supervision/ink pixels. Missing validation pixels are background-only tiles (no supervision mask and no ink); every validation-mask ink pixel is evaluated. Full validation-mask coverage (including the extra background-only tiles) is reported separately.

## Per-representation coverage

| representation | scroll | split | surface | shape (H,W) | complete known tiles | ink tiles | known px | ink px | ink/known | validation px |
|---|---|---|---|---|---|---|---|---|---|---|
| pherc0139-w016 | 0139 | valmask-train | aligned 2.4um L2 pooled | 7020x7220 | 52 | 43 | 500381 | 116584 | 23.3% | 178146 |
| pherc0139-w017 | 0139 | train | aligned 2.4um L2 pooled | 6940x7260 | 82 | 55 | 760923 | 236885 | 31.1% | 0 |
| pherc0139-w028 | 0139 | train | aligned 2.4um L2 pooled | 5880x7940 | 142 | 100 | 1756635 | 438217 | 24.9% | 0 |
| pherc0139-w029 | 0139 | train | aligned 2.4um L2 pooled | 5820x8020 | 54 | 36 | 478776 | 122659 | 25.6% | 0 |
| pherc0139-w035 | 0139 | train | aligned 2.4um L2 pooled | 5660x5100 | 121 | 74 | 1018807 | 321475 | 31.6% | 0 |
| pherc0139-w039 | 0139 | train | aligned 2.4um L2 pooled | 8320x7500 | 61 | 38 | 546650 | 175085 | 32.0% | 0 |
| pherc0139-w040 | 0139 | train | aligned 2.4um L2 pooled | 6220x7760 | 184 | 149 | 1548394 | 687679 | 44.4% | 0 |
| pherc0139-w041 | 0139 | train | aligned 2.4um L2 pooled | 6020x7800 | 56 | 45 | 526815 | 219913 | 41.7% | 0 |
| w035 | 0139 | train | native 9.362um L0 | 5820x5240 | 122 | 89 | 1071121 | 334035 | 31.2% | 0 |
| w039 | 0139 | train | native 9.362um L0 | 8560x7720 | 68 | 39 | 576220 | 182429 | 31.7% | 0 |
| w040 | 0139 | train | native 9.362um L0 | 6400x7980 | 182 | 153 | 1629734 | 716725 | 44.0% | 0 |
| w041 | 0139 | train | native 9.362um L0 | 6200x8020 | 57 | 42 | 555629 | 229884 | 41.4% | 0 |
| w044 | 0139 | train | native 9.362um L0 | 6040x8160 | 110 | 89 | 1190307 | 451297 | 37.9% | 0 |
| pherc0139-w043 | 0139 | holdout | aligned 2.4um L2 pooled | 5940x7900 | 53 | 43 | 433168 | 193692 | 44.7% | 0 |
| pherc0814-46527 | 0814 | valmask-train | aligned 2.4um L2 pooled | 2130x3455 | 39 | 37 | 428993 | 127043 | 29.6% | 161051 |
| pherc1667-w013 | 1667 | train | aligned 2.4um L2 pooled | 10400x19900 | 316 | 197 | 3358655 | 1012042 | 30.1% | 0 |
| pherc1667-w018 | 1667 | train | aligned 2.4um L2 pooled | 10595x24525 | 1248 | 683 | 13899340 | 3165510 | 22.8% | 0 |
| pherc1667-w023 | 1667 | train | aligned 2.4um L2 pooled | 10465x25590 | 510 | 259 | 5404437 | 1295831 | 24.0% | 0 |
| pherc1667-w028 | 1667 | train | aligned 2.4um L2 pooled | 9355x7585 | 86 | 70 | 844786 | 230544 | 27.3% | 0 |
| pherc1667-w029 | 1667 | valmask-train | aligned 2.4um L2 pooled | 9500x7830 | 139 | 85 | 1213836 | 356351 | 29.4% | 382353 |
| pherc1667-w031 | 1667 | holdout | aligned 2.4um L2 pooled | 9370x8045 | 247 | 148 | 2621780 | 624019 | 23.8% | 0 |
| phercparis4-w00 | Paris4 | train | aligned 2.4um L2 pooled | 7990x12990 | 530 | 274 | 5798902 | 1335408 | 23.0% | 0 |
| phercparis4-w01 | Paris4 | train | aligned 2.4um L2 pooled | 12650x9100 | 770 | 438 | 8259384 | 2161149 | 26.2% | 0 |
| phercparis4-w02 | Paris4 | train | aligned 2.4um L2 pooled | 8545x11005 | 430 | 231 | 4621941 | 1071378 | 23.2% | 0 |
| phercparis4-w03 | Paris4 | train | aligned 2.4um L2 pooled | 8575x12810 | 573 | 402 | 6169508 | 2125255 | 34.4% | 0 |
| phercparis4-w05 | Paris4 | train | aligned 2.4um L2 pooled | 12700x18930 | 2320 | 1191 | 31930770 | 6737328 | 21.1% | 0 |
| phercparis4-w06 | Paris4 | train | aligned 2.4um L2 pooled | 12750x9995 | 1000 | 667 | 11074717 | 3443040 | 31.1% | 0 |
| phercparis4-w07 | Paris4 | train | aligned 2.4um L2 pooled | 13010x27035 | 1445 | 971 | 16003870 | 5022838 | 31.4% | 0 |
| phercparis4-w09 | Paris4 | holdout | aligned 2.4um L2 pooled | 8020x18950 | 466 | 288 | 5238005 | 1487875 | 28.4% | 0 |

## Training sampler

- 10,697 staged training tiles (valid surface cubes) from 26 training representations across 4 scrolls.
- Batch 32, scroll quotas adapted from the public 29/22/11/2 out of 64 recipe: 0139=15, 1667=11, Paris4=5, 0814=1.
- 3,473 staged tiles in held-out windings + validation-mask/extra-tile evaluation sets (53 held-out tiles 0139-w043, 247 pherc1667-w031, 466 phercparis4-w09; validation-mask tiles 19+15+26=60 plus 22 extra background-only tiles for full validation masks).

