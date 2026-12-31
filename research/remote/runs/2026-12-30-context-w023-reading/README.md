# Private context-model reading trial

The frozen 8,289-parameter context model was applied to the previously examined PHerc1667 w023 strip at level-2 origin y=7296, x=3968, shape 768 × 2048. The pinned optical reader tested letter heights 110 and 170 on the downsampled map. Every candidate, texture, shuffled-input and organizer-crop trial returned status `none`.

At 110 pixels, the candidate retained one optical sign, with up to two in a null control. At 170 pixels it retained none. The organizer crop also stayed at null level. This is not a verified reading or a successful positive-control crop.

At its validation-calibrated detection threshold, the candidate flagged 3,896 organizer-labeled ink pixels and 3,205 labeled blank pixels. Texture flagged 4,608 and 8,516 respectively at its separate calibrated threshold. Their false-positive rates differ. The same region contained 45,040 labeled ink and 75,178 labeled blank pixels.

## Stitching issue found during review

This archived trial used the old 96-pixel stride and blending ramp designed for the 13-pixel-receptive-field CNN. The context model has a 63-pixel receptive field. Some interior predictions therefore depended on artificial reflected context at patch boundaries.

The scanner now derives its valid interior and maximum stride from the network's receptive radius. The context model uses radius 31 and stride 66, preserving actual neighboring CT context at contributing interior patch positions. At the outer ROI boundary, reflected context remains part of the documented model behavior. The original smaller models retain their earlier radius-6 and stride-96 behavior.

A 256 × 256 constant-image regression check with the actual context network verified complete coverage, finite predictions and uniform output. This catches gaps that would arise from combining radius-31 valid interiors with stride 96. The corrected scanner records radius and stride in each ROI report.

A corrected repetition completed on the existing remote CPU host. The CT digest, model digest, ROI coordinates and labeled pixel counts matched the original trial exactly. The candidate threshold was identical, and comparator thresholds agreed within 1e-12. Its saved report records radius 31 and stride 66.

The corrected candidate flagged 3,594 labeled ink pixels and 2,740 labeled blank pixels at the unchanged threshold, compared with 3,896 and 3,205 under the old spacing. This changes the operating point and does not establish an improvement at matched recall or false-positive rate. The corrected model retained zero optical signs at both letter sizes. Every candidate and control trial again returned `none`. The organizer crop remained at null level, so this is also not a successful OCR positive-control crop.

[Corrected inference and provenance](core/report.json) · [Corrected reading controls](core/ocr/summary.json) · [Corrected comparison image](core/ocr/w023-ocr-inputs.png)

[Original ROI and provenance](report.json) · [Reader controls](ocr/summary.json) · [Input comparison](ocr/w023-ocr-inputs.png)
