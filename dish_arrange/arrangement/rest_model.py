"""Lightweight 3-layer MLP post-release settle predictor for leaning tableware.

    f(r, H, mode, planned tilt, x_free, y_free, cell) -> (settled tilt | not fallen, logit P(bad))

``bad`` = fell flat (within 10 deg of horizontal), unstable, or off the rack (``rest_data.py``).
The tilt head uses Smooth-L1 loss on stable trials, and the fall head uses BCE on all trials.

    python -m dish_arrange.arrangement.rest_model --data out/rest/data.npz --out checkpoints/rest.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("lean", "lean_y")
TILT_MID, TILT_SCALE = 110.0, 30.0
N_CELLS = 4


def features(r, H, mode: str, tilt: torch.Tensor, x_free: torch.Tensor, y_free: torch.Tensor,
             cell: torch.Tensor, n_cells: int = N_CELLS) -> torch.Tensor:
    """(B,) tensors (tilt in degrees, offsets in m, cell long) + scalar geometry / mode -> (B, 8 + n_cells)."""
    B = tilt.shape[0]
    dev, dt = tilt.device, tilt.dtype
    if not torch.is_tensor(r):
        r = torch.full((B,), float(r), device=dev, dtype=dt)
        H = torch.full((B,), float(H), device=dev, dtype=dt)
    if isinstance(mode, str):
        m = torch.zeros(B, len(MODES), device=dev, dtype=dt)
        m[:, MODES.index(mode)] = 1.0
    else:
        m = mode.to(dt)
    oh = F.one_hot(cell.long().clamp(0, n_cells - 1), n_cells).to(dt)
    return torch.cat([(r / 0.1).view(B, 1), (H / 0.1).view(B, 1), m, ((tilt - TILT_MID) / TILT_SCALE).view(B, 1),
                      (x_free / 0.1).view(B, 1), (y_free / 0.01).view(B, 1), oh], 1)


class RestNet(nn.Module):
    def __init__(self, n_in: int = 7 + N_CELLS, hidden: int = 128):
        super().__init__()
        self.n_in, self.hidden = n_in, hidden
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.meta: dict = {}

    def forward(self, f: torch.Tensor):
        o = self.net(f)
        return TILT_MID + TILT_SCALE * o[:, 0], o[:, 1]           # settled tilt (deg), logit P(bad)

    def save(self, path: str, meta: dict):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=self.state_dict(), n_in=self.n_in, hidden=self.hidden, meta=meta), path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "RestNet":
        ck = torch.load(path, map_location=device, weights_only=False)
        m = cls(ck["n_in"], ck["hidden"])
        m.load_state_dict(ck["state"])
        m.meta = ck.get("meta", {})
        for p in m.parameters():
            p.requires_grad_(False)
        return m.to(device).eval()


def load_data(path: str):
    """``path``: an npz of ``rest_data.py`` or a glob of its shards."""
    import glob
    files = sorted(glob.glob(path)) or [path]
    parts = [np.load(f, allow_pickle=False) for f in files]
    keys = ["r", "H", "mode", "tilt", "x", "y", "cell", "settled", "bad", "kind"]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    ok = np.isfinite(d["settled"])
    t = lambda a: torch.as_tensor(np.asarray(a)[ok], dtype=torch.float32)      # noqa: E731
    mode = torch.zeros(int(ok.sum()), len(MODES))
    for k, m in enumerate(MODES):
        mode[:, k] = torch.as_tensor((d["mode"][ok] == m).astype(np.float32))
    X = features(t(d["r"]), t(d["H"]), mode, t(d["tilt"]), t(d["x"]), t(d["y"]), t(d["cell"]).long())
    return X, t(d["settled"]), t(d["bad"]), np.asarray(d["kind"])[ok], np.asarray(d["mode"])[ok]


def auc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label > 0.5], score[label < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train(data: str, out: str, epochs: int = 3000, lr: float = 3e-3, val_frac: float = 0.2, seed: int = 0,
          hidden: int = 128, wd: float = 1e-4) -> dict:
    torch.manual_seed(seed)
    X, y, bad, kind, mode = load_data(data)
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    nv = int(round(val_frac * n))
    va, tr = perm[:nv], perm[nv:]
    net = RestNet(X.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos_w = float((1 - bad[tr]).sum() / bad[tr].sum().clamp(min=1))
    for ep in range(epochs):
        net.train()
        pred, logit = net(X[tr])
        good = bad[tr] < 0.5
        l_t = F.smooth_l1_loss(pred[good], y[tr][good], beta=2.0) / TILT_SCALE
        l_b = F.binary_cross_entropy_with_logits(logit, bad[tr])
        loss = l_t * 10.0 + l_b
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    rep = dict(n=n, n_train=int(tr.numel()), n_val=nv, pos_weight_unused=pos_w, epochs=epochs)
    with torch.no_grad():
        for name, idx in (("train", tr), ("val", va)):
            pred, logit = net(X[idx])
            good = (bad[idx] < 0.5).numpy()
            err = np.abs(pred.numpy() - y[idx].numpy())
            rep[name] = dict(mae_deg=float(err[good].mean()), median_ae_deg=float(np.median(err[good])),
                             p90_ae_deg=float(np.percentile(err[good], 90)),
                             auc_bad=auc(logit.numpy(), bad[idx].numpy()),
                             bad_rate=float(bad[idx].mean()),
                             acc_bad=float(((logit.numpy() > 0) == (bad[idx].numpy() > 0.5)).mean()))
            per = {}
            for km in sorted(set(zip(kind[idx.numpy()], mode[idx.numpy()]))):
                sel = (kind[idx.numpy()] == km[0]) & (mode[idx.numpy()] == km[1])
                g = sel & good
                per[f"{km[0]}/{km[1]}"] = dict(n=int(sel.sum()), mae_deg=float(err[g].mean()) if g.any() else None,
                                               auc_bad=auc(logit.numpy()[sel], bad[idx].numpy()[sel]),
                                               bad_rate=float(bad[idx].numpy()[sel].mean()))
            rep[name]["per_kind_mode"] = per
    net.save(out, meta=dict(report=rep, data=str(data)))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="out/rest/data.npz")
    ap.add_argument("--out", default="checkpoints/rest.pt")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=128)
    args = ap.parse_args()
    rep = train(args.data, args.out, epochs=args.epochs, hidden=args.hidden)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
