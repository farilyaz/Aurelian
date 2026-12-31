# Private independent-source investigation

The official current ink dataset contains additional collections beyond the four scrolls in our existing aligned 9 µm manifest. The newly identified candidates have not been used in Aurelian training or model selection. This is a metadata investigation. No detection scores on these sources are established.

## Verified sources

The organizer README lists `0009b`, `0500p2` and `841` among its additional collections. Its label descriptions distinguish fragment infrared-derived annotations from scroll labels built from manual strokes and iterative pseudo-labeling. Public bucket listings expose the following candidates.

- [Official ink-label documentation](https://scrollprize.org/data/datasets/ink-labels-README.md)
- [PHerc0841 w00 collection](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/841/w00)
- [0009b candidate](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/0009b/auto_grown_20250919055754487_inp_hr_2um)
- [0500p2 collection](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/0500p2)
- [Terms linked from the organizer README](https://dl.ash2txt.org/LICENSE.txt)

The linked terms require review before public redistribution or textual revelations. No new terms were accepted during this investigation. All current work remains private.

## PHerc0841 metadata findings

Small metadata objects were fetched directly over verified HTTPS with a 64 KiB per-object cap. The saved records contain their exact URLs and parsed contents.

- Level 0 CT and labels share a shape of 65 × 15872 × 18944.
- At level 2, CT is 17 × 3968 × 4736, while ink labels and the validation mask are 65 × 3968 × 4736.
- The CT multiscale attributes declare unit z scale at all listed levels, despite the observed reduction in depth count.
- CT attributes reference a 2.403 µm source acquisition, while `meta.json` identifies a transformed mesh and a 4.681 µm volume.
- Validation and supervision masks are separately available in the bucket.

These facts preclude reusing the current 109-plane, center-index-54 surface loader unchanged. In particular, CT depth index 8 and label index 32 are a possible central-plane correspondence that requires confirmation. Equal lateral dimensions alone do not establish correct physical sampling or annotation alignment.

Before evaluation, verify center-plane correspondence and voxel spacing from authoritative acquisition/render documentation or coordinate metadata, inspect a remote bounded crop with its validation/ink overlays, and confirm mask class semantics. Keep this scroll out of training and checkpoint selection. Preserve both label versions and select a documented version before inspecting model results.

[Original-level metadata](841-metadata.json) · [Level-2 geometry and mesh references](841-test-metadata.json)

## Native-grid pilot and loader correction

`ink_841_pilot.py` was launched on the existing remote CPU host using the frozen 8,289-parameter context checkpoint and original CNN/texture comparators. It accesses CT, validation mask and ink labels at native level 0, requires exactly matching shapes, and uses depth index 32. Lateral 4 × 4 averaging produces 128 × 128 CT inputs. A reduced label survives only when all 16 native pixels are reviewed and their ink labels agree.

Candidate locations are chosen using only the validation mask, with seed 9241, up to 96 candidate cells and at most three accepted crops. The transfer cap is 256 MiB. Model digests and training manifests are checked before use. Dataset payloads remain remote.

This tests packaged array-coordinate correspondence while leaving the conflicting physical scan references unresolved. The original strict-chunk pilot completed with no crops. Native probing then showed an available validation-mask chunk and CT chunk at the same location, with the ink-label chunk absent. The first implementation rejected sparse ink chunks, so its empty result does not establish absence of useful annotations. [Original report](841-pilot-report.json)

The corrected ink reader honors the declared zero fill for HTTP 404 chunks while retaining explicit review-mask and CT requirements. HTTP 403 and server errors propagate. The targeted store test confirmed that distinction. Missing chunks represent fill values under the [Zarr v2 specification](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html). This policy applies only to the ink-label store and does not substitute CT or review-mask values.

With that correction, the validation-mask pilot accepted three crops totaling 49,152 mask-admitted blank pixels and zero ink pixels. AP is undefined for this sample. It used 51,137,347 transferred bytes. [Corrected validation pilot](841-sparse-pilot-report.json)

The small mask-pyramid inspection found nonzero coverage at depth plane 32. Missing mask chunks were recorded as unavailable, and only returned chunks contributed to counts. [Coverage inspection](841-mask-inspection.json)

A separate pilot using the organizer's supervision-mask regions was launched with the same frozen models and geometric reduction. PHerc0841 remains excluded from all fitting and checkpoint selection. This is an exploratory follow-up after observing the all-blank validation sample. Its remote log is `aurelian-841-supervision-pilot.log`, with expected summary `aurelian-841-supervision-pilot/report.json`.

That follow-up completed with three crops, 9,057 labeled ink pixels and 38,222 labeled blank pixels. One crop contained ink and blank labels; the other two contained only blank labels. It transferred 51,143,406 bytes. The context CNN failed to transfer positively in this small sample.

| Frozen model | Pooled AP | Crop-balanced AP | ROC AUC |
| --- | ---: | ---: | ---: |
| Context CNN | 0.112 | 0.123 | 0.156 |
| Original CNN | 0.151 | 0.165 | 0.351 |
| Original texture | 0.304 | 0.322 | 0.628 |

These are agreements with organizer labels in a tiny, spatially correlated sample selected from the supervision mask. They are not official prize scores. No target data entered training or model selection. The native sampling correspondence is explicit, while the conflicting physical scan references remain unresolved. The supervision-mask follow-up was chosen after the first validation sample contained no ink, so it is exploratory. None of these results establish readable text.

![All three supervision-mask pilot crops at fixed prediction scale](841-supervision-pilot.png)

[Full metrics, native coordinates and checkpoint hash](841-supervision-pilot-report.json)

Expanded Paris4 preparation and training have completed. Its 96 Paris4 crops expand sampling within training scrolls and do not create another held-out scroll. [Expanded-data results](../2026-12-30-context-expanded/README.md)
