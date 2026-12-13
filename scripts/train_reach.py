"""Train the reach factor on IK labels (CPU, minutes).

    python scripts/train_reach.py --labels out/reach/labels.npz --out out/reach/reach.pt

Reports held-out AUC / accuracy overall and on the near-horizontal-approach subset (the
orientation family the flip policy's release poses belong to), and writes train_log.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dish_arrange.arrangement.reach import ReachFactor  # noqa: E402


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC by the rank statistic (no sklearn dependency)."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks over ties
    s = scores[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(model, pos, R, y, mask=None):
    with torch.no_grad():
        lg = model.logits(pos, R).numpy()
    yy = y.numpy()
    if mask is not None:
        lg, yy = lg[mask], yy[mask]
    return {"auc": auc(lg, yy), "acc": float(((lg > 0) == (yy > 0.5)).mean()), "n": int(len(yy)),
            "pos_rate": float(yy.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="out/reach/labels.npz")
    ap.add_argument("--out", default="out/reach/reach.pt")
    ap.add_argument("--label", default="y", choices=["y", "y_retry"],
                    help="y = strict (first IK solve inside margin); y_retry = judge-style with retries")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--n_freq", type=int, default=4,
                    help="Fourier position features; 0 = raw metres (AUC 0.949 vs 0.957 at 30 epochs)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)

    d = np.load(a.labels)
    pos = torch.as_tensor(d["pos"], dtype=torch.float32)
    R = torch.as_tensor(d["rot"], dtype=torch.float32)
    y = torch.as_tensor(d[a.label], dtype=torch.float32)
    n = len(y)
    perm = np.random.default_rng(a.seed).permutation(n)
    n_tr = int(0.9 * n)
    tr, te = perm[:n_tr], perm[n_tr:]
    horiz_te = (np.abs(d["rot"][te][:, 2, 2]) < 0.3)   # approach axis within ~17 deg of horizontal
    vert_te = d["rot"][te][:, 2, 2] < -0.9

    model = ReachFactor(hidden=a.hidden, n_freq=a.n_freq)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    log = {"args": vars(a), "n_train": n_tr, "n_test": len(te), "epochs": []}
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        order = torch.randperm(n_tr)
        tot = 0.0
        for i in range(0, n_tr, a.batch):
            b = tr[order[i:i + a.batch].numpy()]
            lg = model.logits(pos[b], R[b])
            loss = F.binary_cross_entropy_with_logits(lg, y[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        ev = evaluate(model, pos[te], R[te], y[te])
        log["epochs"].append({"epoch": ep + 1, "train_bce": tot / n_tr, "test_auc": ev["auc"],
                              "test_acc": ev["acc"], "time_s": time.time() - t0})
        print(f"ep {ep + 1:3d}  bce {tot / n_tr:.4f}  held-out auc {ev['auc']:.4f} acc {ev['acc']:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)
    train_time = time.time() - t0

    final = {"all": evaluate(model, pos[te], R[te], y[te]),
             "near_horizontal": evaluate(model, pos[te], R[te], y[te], horiz_te),
             "near_vertical_down": evaluate(model, pos[te], R[te], y[te], vert_te)}
    log.update({"train_time_s": train_time, "final": final})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model.save(a.out, meta={"label": a.label, "final": final, "labels_file": a.labels})
    with open(os.path.join(os.path.dirname(a.out) or ".", "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(final, indent=2))
    print(f"train time {train_time:.0f}s  saved {a.out}")


if __name__ == "__main__":
    main()
