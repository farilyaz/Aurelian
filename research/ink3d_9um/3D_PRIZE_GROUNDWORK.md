# 3D Ink Detection Prize — data and model audit (2026-12-30)

This is groundwork only; **no raw-CT crop-only 3D model was trained or validated**, so nothing here is a 3D-prize submission.

- Prize rules (scrollprize.org/prizes): input a single raw CT crop ≤2.5 mm per side, output ink inside the crop, no external info/segmentation; intermediate surfaces/fibers may be predicted from the same crop; public DINOVOL/ATLAS-15k and community models (reader-v3/v4, ink_9um, m7) are allowed; no training on the reserved highest-z third of the 13 eligible first-listed volumes; code/weights/training-data list/public release required by 2027-01-10.
- `3d_prize_volumes.json` records the 13 eligible scrolls and first-listed original volume shapes/chunks from S3 (e.g., PHerc0125 [20840,8387,8387], PHerc0191 [18977,8387,8387], PHerc1447 [24297,8343,8343]; all uint8, chunks 128³, uncompressed).
- Public crop-only baseline inspected locally: `scrollprize/ink_paris4_3d_4.8um_gambiarra` (24.5 M-param 3D residual U-Net; 128³ 2.4 µm crops pooled to 64³ at 4.8 µm; trained on 2,929 ink + 6,698 no-ink PHercParis4 3D scribbles; SHA-256 a3986efb473364251af075bbcfa1a982a21a08106d7a5d48b9e954dfeca1a433) and `scrollprize/ink_3d_dino_guided` (142 M-param DINO-guided 3D U-Net, 256³ input, 78k EMA checkpoint, not downloaded). Neither was evaluated here.
- Eligible scrolls are disjoint from the Ink3D-9um training scrolls PHerc0139/1667/Paris4/0814, so those surface labels could be used for 3D prior training, but the crop-only path and reserved-region compliance remain untested.
