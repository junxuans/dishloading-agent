# Pretrained Lightweight Physical Checker Checkpoints

This folder contains the two compact MLP checkpoints evaluated in Table II of the final report
([report/report.pdf](../report/report.pdf)) so the checker-assisted agent works out of the box:

| File | Size | Architecture | Training Data | Held-out Metric |
| --- | --- | --- | --- | --- |
| `rest.pt` | 140 KB | 3-layer MLP (`hidden=128`, SiLU) | 2,456 MuJoCo single-dish settle rollouts | **2.4° MAE** on settled tilt, **0.987 AUC** on fall/instability |
| `reach_coll.pt` | 1.1 MB | 3-layer MLP (`hidden=512`, Fourier pose features + 6D rotation) | 100k FR3 poses with full MuJoCo collision labels (v2) | **0.9822 AUC / 92.8% acc** (0.9800 near-horizontal) |

## Retraining from Scratch

```bash
# 1. Post-release settle predictor (checkpoints/rest.pt)
python -m dish_arrange.arrangement.rest_data --out out/rest/data.npz --workers 16
python -m dish_arrange.arrangement.rest_model --data out/rest/data.npz --out checkpoints/rest.pt

# 2. Collision-aware reachability classifier v2 (checkpoints/reach_coll.pt)
python scripts/gen_reach_labels.py --n 100000 --procs 8 --collisions --out out/reach/labels_coll.npz
python scripts/train_reach.py --labels out/reach/labels_coll.npz --out checkpoints/reach_coll.pt
```
