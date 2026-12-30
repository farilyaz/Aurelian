# Raw 3D ink replication

The 143,073-parameter InkNet consumes one 96³ raw CT crop. Paris4 contributed 1,068 training crops and PHerc0139 contributed 57. The optimizer alternated acquisitions for 8,544 updates. Acquisition-balanced validation loss selected the checkpoint.

| PHerc1667 method | Point AP | Crop-balanced AP |
| --- | ---: | ---: |
| Two-scroll GPU InkNet | 0.195 | 0.190 |
| Two-scroll CPU InkNet | 0.170 | 0.163 |
| Paris4-only GPU InkNet | 0.207 | 0.196 |
| Raw intensity | 0.233 | 0.227 |
| Texture logistic regression | 0.231 | 0.221 |
| Texture ExtraTrees | 0.238 | 0.230 |

The 16 PHerc1667 crops span w029 and w031. The raw target was excluded from fitting. The GPU run reused the CPU test crops, so its gain measures reproducibility across runs on a known cohort. The paired interval for CUDA versus ExtraTrees was −0.082 to +0.061. Training on the $0.22/hour 3090 took 136 seconds. The checkpoint was verified and the pod was stopped.

[Weights](best.pt) · [Frozen thresholds](frozen.json) · [Per-winding metrics](result.json) · [Training settings](run.json) · [Source URLs](sources.json)

From this directory, verify `shasum -a 256 -c SHA256SUMS`. The trainer in `train_ink.py` uses reviewed 96³ cubes and manifests. A fabricated forward pass checks loading and shape without touching scan data.

```python
import torch
from ink import InkNet

model = InkNet().eval()
model.load_state_dict(torch.load('best.pt', weights_only=True, map_location='cpu')['model'])
with torch.inference_mode():
    scores = model(torch.zeros((1, 1, 96, 96, 96), dtype=torch.uint8)).sigmoid()
```
