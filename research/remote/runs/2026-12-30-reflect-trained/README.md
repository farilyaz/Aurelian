# Private reflected-context training experiment

A compact center-plane CNN trained with reflected image context improved mean crop-balanced average precision from 0.272 to 0.293 on four PHerc1667 windings. The matched texture baseline scored 0.197. Performance remains poor on the two repeated windings w029 and w031. This checkpoint is a private research candidate.

![Comparison on primary and repeat windings, with separate vertical scales](comparison.png)

## Training and selection

The experiment reused the previous 19 PHerc0139 and 24 Paris4 training tiles, the existing PHerc0139 w041 and PHerc0814 validation cohort, source balancing, augmentations, AdamW settings, random seed 6119 and 640 updates. The architecture is the same small single-plane SlabNet. A seven-pixel reflected halo is applied to the normalized image during every training and inference call and removed from the prediction. The checkpoint was selected solely by mean winding validation AP at 80-step intervals. PHerc1667 labels did not enter optimization or checkpoint selection.

The change was motivated by earlier PHerc1667 control results, and all test crops had been examined previously. These are follow-up test results. Further independent regions are required to assess the improvement.

## Matched real-data evaluation

| PHerc1667 winding | Trained with reflection | Original CNN | Original with reflected inference | Texture |
| --- | ---: | ---: | ---: | ---: |
| w013 | 0.095 | 0.077 | 0.091 | 0.080 |
| w018 | 0.302 | 0.323 | 0.304 | 0.268 |
| w023 | 0.327 | 0.273 | 0.222 | 0.080 |
| w028 | 0.448 | 0.415 | 0.426 | 0.359 |
| Primary mean | 0.293 | 0.272 | 0.261 | 0.197 |
| w029 | 0.020 | 0.024 | 0.024 | 0.044 |
| w031 | 0.032 | 0.030 | 0.033 | 0.032 |
| Repeat mean | 0.026 | 0.027 | 0.028 | 0.038 |

Primary windings have six frozen crops each. Repeated windings have five each. Metrics include exactly the same reviewed pixels for all methods within a crop. Constant-input predictions supply a prevalence control in the full results. Reflection training improves three primary windings and reduces performance on w018. No statistical significance or broad superiority is established by this table.

[Frozen training manifest, selection history and checkpoint digest](frozen.json) · [All real-data metrics, comparison hashes and source coordinates](result.json) · [Candidate weights](reflect.pt)

The remote CPU checks verified output dimensions, backpropagation through reflection and spatially uniform predictions for constant input. Model evaluation and artifact collection completed on the existing host. Dataset payloads stayed on that host.

## Reproduction on the staged remote host

Run from the private remote working directory with its existing Python environment and verified staging manifests. Use a fresh output directory. The first command completes and freezes the candidate before the second command evaluates PHerc1667.

```sh
export CUDA_VISIBLE_DEVICES=""
venv/bin/python ink_reflect_train.py freeze surface-folio aurelian-paris-train aurelian-1667-test aurelian-cross-scroll aurelian-reflect-trained
venv/bin/python ink_reflect_train.py evaluate surface-folio aurelian-paris-train aurelian-1667-test aurelian-cross-scroll aurelian-reflect-trained
```

The checkpoint retains the SlabNet state-dictionary format. Inference requires `ReflectNet` from `ink_reflect_train.py` to reproduce its boundary behavior.

## Reading follow-up

A remote CPU run completed for the same w013 strip used in the earlier optical audit, at level-2 origin y=4224, x=384 and shape 1024 × 3072. It used the candidate checkpoint, the original validation cohort to calibrate its detection threshold, and the pinned optical reader at 172 pixels per letter with reference line positions.

The candidate flagged 16,463 reviewed ink pixels and 18,233 reviewed blank pixels at its frozen validation threshold. Texture flagged 29,538 ink and 58,656 blank pixels at its own threshold. These operating points have different false-positive rates and do not directly establish comparative recall.

The reader returned `none` for the candidate, texture and shuffled-input arms. Both the candidate and shuffled-input maps produced one retained optical sign. The organizer crop produced six and returned `too_few`. The candidate sign overlapped one organizer sign, but their assigned glyphs disagreed. These outputs provide no verified letter or transcription. Visual inspection shows substantial fiber-like structure still present in the candidate map.

![Candidate, texture and organizer output for the same registered w013 strip](reading/ocr/w013-ocr-inputs.png)

[Frozen-threshold detections and CT provenance](reading/report.json) · [All reader controls](reading/ocr/summary.json) · [Spatial and glyph comparison](reading/ocr/concordance.json)
