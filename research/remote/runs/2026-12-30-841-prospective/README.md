# Prospective PHerc0841 spatial follow-up

Six new crop footprints were evaluated using the context CNN and original texture model specified before fetching the test data. The context model scored 0.0838 crop-balanced AP versus 0.1037 for texture. The prespecified primary difference was **-0.0199 AP**. A uniform-score control scored 0.1062. The result supplies no positive transfer evidence for the context model.

## Frozen plan and operational amendment

[Protocol](protocol.json) was committed as `844ab4a` before the run. It fixed model hashes, seed 83017, organizer supervision-mask selection, a maximum of 192 candidate cells and six accepted crops. Prior crop footprints and a native-grid probe were excluded. Each accepted footprint was also excluded from subsequent sampling, with the recorded spatial margin. Neither model was refitted, and polarity was retained.

A connection reset interrupted the first attempt after three saved crops. [The transport amendment](transport-amendment.md), committed as `216e5de`, records the restart and changes the conservative cumulative transfer bound from 256 to 384 MiB. The resume verified saved predictions and continued after the last accepted crop in the original shuffled ordering. Intervening rejected candidates could be revisited. The resumed attempt transferred 51,146,831 bytes. The first attempt's precise byte count was unavailable. This deviation affects the transport and candidate replay history and is retained alongside the result.

## Results

| Frozen method | Pooled AP | Crop-balanced AP | ROC AUC |
| --- | ---: | ---: | ---: |
| Context CNN | 0.0859 | 0.0838 | 0.4153 |
| Original CNN | 0.1108 | 0.1082 | 0.4622 |
| Original texture | 0.1073 | 0.1037 | 0.4762 |
| Uniform score | 0.1090 | 0.1062 | 0.5000 |

There were 10,352 ink-labeled and 84,613 blank-labeled reduced pixels. Three crops contained both classes, and three contained only blank labels. Class frequencies and spatial correlation constrain interpretation. The uniform control is weighted to the same crop-balanced population.

The verification recomputed the primary AP values directly from saved arrays and checked protocol identity, model identity, separation from previous and accepted footprints, class counts, finiteness and the amended transfer bound. Only reports and hashes were collected locally. Dataset payloads remain on the remote host.

[Full source and per-crop report](report.json) · [Verification and artifact ledger](verification.json)

These locations were sampled prospectively within an already examined scroll. Earlier PHerc0841 results motivated the study. Organizer-label provenance, conservative native-grid reduction and conflicting physical scan references remain as documented in the source investigation. The result does not establish readable text or translation, and no release change follows from this test.
