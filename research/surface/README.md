# Surface depth ablation

The detector conditions on a published unwrapped surface. A tree model reads nine depth planes near the center of the slab at approximately 9.4–9.6 µm depth spacing. Its controls use the middle plane alone and ordered depth reversed with the same trained weights. This is a surface-conditioned experiment.

The training cohort is PHerc0139 w035, w039 and w040, with w041 reserved for validation. The external cohorts are PHerc0814 and PHerc1667. Only reviewed mask pixels enter fitting and scoring. The native preparation applies spatial exclusion around sampled physical boxes.

The run used 19 training tiles, 5 validation tiles and 15 external test tiles. It transferred 43.8 MB to the existing remote CPU host. The classifier was retrained from the saved manifest order and reproduced every reported depth score before exporting the weights. Each held-out segment has five tiles.

| Winding | Ink / blank pixels | Center intensity | Center texture | Depth | Reversed depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc0139 w041, validation | 8,215 / 26,610 | 0.225 | 0.190 | 0.212 | 0.222 |
| PHerc0814 46527 | 6,767 / 37,219 | 0.084 | 0.084 | 0.101 | 0.073 |
| PHerc1667 w029 | 1,060 / 49,003 | 0.026 | 0.024 | 0.025 | 0.020 |
| PHerc1667 w031 | 2,170 / 30,779 | 0.034 | 0.031 | 0.080 | 0.030 |

Values are crop-balanced average precision. Ordered depth beat reversal on all three external segments. On w029, raw intensity was slightly stronger. PHerc0814 depth ROC AUC was 0.479, and reversal reached 0.505. That difference and the small sample limit any claim of general transfer. The row images illustrate the predictions on matched coordinates. Gray in the label panels marks unreviewed pixels. [Point AP, AUC, counts and exact sources](result.json)

![Matched CT and model comparisons on the external crops](label-examples.png)

The figure shows the saved crop with the most annotated ink pixels in each winding. Selection used label occupancy, without consulting prediction scores. [Displayed crop coordinates](label-examples.json)

### Independent Paris4 check

The already-fitted weights were then evaluated on five tiles each from Paris4 w00 and w01, an unseen scroll for this surface model. Ordered depth scored 0.109 and 0.114 crop-balanced AP. Raw center intensity scored 0.148 and 0.160. Reversed depth also beat ordered depth in both windings. This follow-up narrows the earlier depth gains to particular regions. [Frozen weight hash, coordinates and complete metrics](paris4-external.json)

![Same-model depth reversal on both independent Paris4 windings](paris4-external.png)

[Trained models](models.joblib) · [Weights checksum](models.sha256) · [Deterministic weight export](export_weights.py)

```sh
cd research/surface
shasum -a 256 -c models.sha256
PYTHONPATH=../ink3d python predict.py slab.npy scores.npz
```

The input is an aligned `uint8` array with shape `(9, 128, 128)`. Respect the plane order and physical spacing in the manifest. The script exports intensity, texture, ordered depth and reversed-depth arrays. Load these pickle-based weights only from a trusted checkout.

Run on remote Linux with the [research dependency list](../requirements-cpu.txt) and PyTorch. The index command only enumerates object metadata. The preparation caps payload reads at 5 GiB.

```sh
cd research/surface
python label_index.py papyrus-label-aliases.json
PYTHONPATH=../ink3d python surface_ablation.py output
```

[Official ink labels](https://scrollprize.org/data_datasets#ink-labels-2026-07)
