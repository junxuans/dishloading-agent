"""Collect single-dish MuJoCo settle rollouts for training the post-release settle predictor.

For each leaning dish kind and mode, places the dish at a sampled rack pose
(``orientation.posed_rack``), simulates settling without the gripper (``policy.settle_in_place``),
and records the final resting tilt and failure/instability flags.

    python -m dish_arrange.arrangement.rest_data --out out/rest/data.npz --workers 16
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

# (kind, mode): tilt sweep (lo, hi, step deg), x range (m), y range (m), repetitions of the tilt grid per cell
SWEEPS = {
    ("bowl", "lean_y"): dict(tilt=(85.0, 145.0, 2.0), x=(0.0, 0.0), y=(-0.002, 0.002), reps=6),
    ("bowl", "lean"): dict(tilt=(85.0, 145.0, 2.5), x=(-0.12, 0.12), y=(0.0, 0.01), reps=4),
    ("plate", "lean"): dict(tilt=(50.0, 130.0, 2.0), x=(-0.11, 0.11), y=(0.0, 0.01), reps=8),
}
N_CELLS = 4


def tasks(seed: int = 0, scale: float = 1.0):
    rng = np.random.default_rng(seed)
    out = []
    for (kind, mode), sw in SWEEPS.items():
        lo, hi, st = sw["tilt"]
        grid = np.arange(lo, hi + 1e-9, st)
        reps = max(1, int(round(sw["reps"] * scale)))
        for cell in range(N_CELLS):
            for _ in range(reps):
                for t in grid:
                    out.append(dict(kind=kind, mode=mode, cell=cell,
                                    tilt=float(np.clip(t + rng.uniform(-st / 2, st / 2), lo, hi)),
                                    x=float(rng.uniform(*sw["x"])), y=float(rng.uniform(*sw["y"]))))
    rng.shuffle(out)
    return out


_ENV = {}


def _env(kind: str):
    if kind not in _ENV:
        from ..env import DishArrangeEnv
        from .demo_scene import full_loop_scene
        env = DishArrangeEnv(full_loop_scene(n_mugs=0, n_bowls=int(kind == "bowl"), n_plates=int(kind == "plate")))
        env.reset(seed=0, randomize=False)
        _ENV[kind] = (env, env.get_state(), env.object_ids[0])
    return _ENV[kind]


def settle_one(t: dict) -> dict:
    from . import policy
    from .orientation import posed_rack
    env, s0, oid = _env(t["kind"])
    env.set_state(s0)
    cfg = env.cfg.rack
    T_ro = posed_rack(cfg, env.assets[oid], t["mode"], t["tilt"], t["cell"], x=t["x"], y=t["y"])
    T_w = cfg.T_world_rack() @ T_ro
    t0 = time.perf_counter()
    try:
        T_s, stable = policy.settle_in_place(env, oid, T_w)
        f = policy.facing(env, oid)
        sup = env.object_supports(oid)
        err = ""
    except Exception as e:                      # e.g. a MuJoCo narrowphase abort on a deep initial contact
        T_s, stable, f, sup, err = T_w, False, dict(tilt_deg=float("nan"), opening="?"), [], str(e)[:120]
    r, H = policy.rim_geometry(env.assets[oid])
    tilt_s = float(f["tilt_deg"])
    flat = bool(tilt_s >= 170.0 or tilt_s <= 10.0)
    off = "rack" not in sup
    return dict(t, r=float(r), H=float(H), settled=tilt_s, opening=f["opening"], stable=bool(stable),
                supports=list(sup), flat=flat, off_rack=bool(off), bad=bool((not stable) or off or flat or err),
                slid_cm=float(100 * np.linalg.norm(T_s[:3, 3] - T_w[:3, 3])), err=err,
                sec=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("out/rest/data.npz"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the repetitions per (kind, mode, cell)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (timing / debugging)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="this job's shard of the task list (SLURM array index)")
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    T = tasks(args.seed, args.scale)
    T = T[args.shard::args.nshards]
    if args.limit:
        T = T[: args.limit]
    print(f"{len(T)} settles on {args.workers} workers", flush=True)
    t0 = time.perf_counter()
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(settle_one, T, chunksize=4)):
            rows.append(r)
            if (k + 1) % 100 == 0 or k + 1 == len(T):
                print(f"  {k + 1}/{len(T)}  {time.perf_counter() - t0:.0f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["cell", "tilt", "x", "y", "r", "H", "settled", "stable", "flat", "off_rack", "bad", "slid_cm", "sec"]
    np.savez_compressed(args.out, **{k: np.array([r[k] for r in rows]) for k in keys},
                        kind=np.array([r["kind"] for r in rows]), mode=np.array([r["mode"] for r in rows]),
                        opening=np.array([r["opening"] for r in rows]),
                        rows=json.dumps(rows))
    print(f"wrote {args.out} ({len(rows)} rows, {time.perf_counter() - t0:.0f}s)")
    for (kind, mode) in SWEEPS:
        sel = [r for r in rows if r["kind"] == kind and r["mode"] == mode]
        if sel:
            print(f"  {kind}/{mode}: n={len(sel)} bad={sum(r['bad'] for r in sel)} flat={sum(r['flat'] for r in sel)} "
                  f"unstable={sum(not r['stable'] for r in sel)} off_rack={sum(r['off_rack'] for r in sel)}")


if __name__ == "__main__":
    main()
