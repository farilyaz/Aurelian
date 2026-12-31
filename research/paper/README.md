# Aurelian research manuscript

The research manuscript combines surface review, SwitchBench alarms, compact ink detection, transfer experiments and optical reading controls.

- [Formatted paper](output/pdf/aurelian-research.pdf)
- [Editable manuscript](manuscript.md)
- [PDF build script](build_pdf.py)

The current draft includes ten references, two figures and the negative results that constrain the claims. It records the project name's dedication to Aurelian as Restitutor Orbis. It reports no verified new text or translation. It reports no verified new text or translation. Scan-derived material follows the CC BY-NC 4.0 terms in [DATA.md](../../DATA.md).

## Evidence index

| Paper material | Experiment record |
| --- | --- |
| Reviewer-guided adjacent-winding correction | [Public reviewed case](https://github.com/farilyaz/Aurelian/tree/64648d98031aef51386db1349485401be3232905/cases/pherc0139-w045-w046) |
| SwitchBench counts and spatial subset | [Private progress review](../RESEARCH_LOG.md) and public snapshot `8b26b58` |
| Original 143,073-parameter GPU models | [Historical run](../remote/runs/2026-12-29-a5000/README.md) |
| Original two-source model | [Historical transfer evaluation](../remote/runs/2026-12-29-mixed-result/README.md) |
| GPU replication | [Historical replication](../remote/runs/2026-12-30-gpu-replication/README.md) |
| Center-context model | [Frozen results and weights](../remote/runs/2026-12-30-context-trained/README.md) |
| Nine-plane context model | [Frozen results and weights](../remote/runs/2026-12-30-depth-context/README.md) |
| Longer training | [Selection history](../remote/runs/2026-12-30-context-long/README.md) |
| Expanded training and matched texture | [Controlled comparison](../remote/runs/2026-12-30-context-expanded/README.md) |
| PHerc0841 transfer and sparse labels | [Source investigation](../remote/runs/2026-12-30-independent-sources/README.md) |
| Contrast controls | [Diagnostic](../remote/runs/2026-12-30-contrast-audit/README.md) |
| Multiscale and contrast-invariant texture | [Controlled feature experiment](../remote/runs/2026-12-30-multiscale-texture/README.md) |
| Prospectively sampled PHerc0841 follow-up | [Frozen protocol and verified result](../remote/runs/2026-12-30-841-prospective/README.md) |
| PHerc0841 projection relationship | [Exact native-grid comparison](../remote/runs/2026-12-30-841-projection-check/README.md) |
| Projection as detector input | [Fixed-model representation comparison](../remote/runs/2026-12-30-841-projection-input/README.md) |
| Historical PHerc1218 lead confirmation | [Saved geometry review](../LEAD1218_REVIEW.md) |
| Reading and corrected overlap | [Matched rerun](../remote/runs/2026-12-30-context-w023-reading/README.md) |

## Rebuild

Use Python with ReportLab and Pillow installed.

```sh
python submission/paper/build_pdf.py
pdftoppm -r 90 -png submission/paper/output/pdf/aurelian-research.pdf /tmp/aurelian-page
```

The PDF was rendered and checked visually. The plot helper now derives axis limits from the actual result range, preventing clipping of the w023 context score. Paper figures are local project outputs. The artifact includes no raw CT datasets.
