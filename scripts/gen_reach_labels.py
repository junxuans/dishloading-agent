"""IK-labelled reach dataset for the learned reach factor (dish_arrange/arrangement/reach.py).

Samples TCP poses in the workspace in front of the FR3 and labels each one with the same
judge the planner uses at decode time: ``solve_ik`` from HOME_Q, plus the joint-limit margin
``LIMIT_MARGIN`` of ``planning/pick_place.py`` (a solution hugging a limit is useless to the
trajectory planner). Two labels are stored:

* ``y``       strict (the brief): first solve from HOME_Q (n_restarts=3) succeeds AND every
              joint is >= LIMIT_MARGIN inside its range.
* ``y_retry`` judge-like: as ``ik_to_tcp`` does, a converged-but-at-limit solution is retried
              from a few random postures; positive if any retry clears the margin.

Orientation sampling: uniform rotations filtered to "hand not pointing up" (approach z <= 0.3),
plus two oversampled families that the release poses of the flip policy live in: near-horizontal
approach with a random roll, and near-vertical-down approach. ``family`` records which.

Usage (login node, CPU only):
    python scripts/gen_reach_labels.py --n 100000 --procs 8 --out out/reach/labels.npz
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dish_arrange.contracts import ARM_JOINTS, HOME_Q  # noqa: E402
from dish_arrange.planning.pick_place import LIMIT_MARGIN  # noqa: E402

POS_LO = np.array([0.15, -0.75, 0.00])
POS_HI = np.array([0.85, 0.75, 0.50])
RACK_LO = np.array([0.18, -0.60, 0.04])    # RACK_V3 release region (oversampled)
RACK_HI = np.array([0.72, 0.20, 0.35])
MAX_UP = 0.3            # approach axis world-z component above this = hand points up (never wanted)
HORIZ_BAND = 0.3        # |approach z| below this = "near-horizontal" family (rim grasps, levelled handle)
VERT_COS = -0.9         # approach z below this = "near-vertical-down" family (top pinches)
FAMILY_FRAC = (0.6, 0.2, 0.2)   # uniform / horizontal / vertical-down


# ----------------------------------------------------------------------------- sampling
def _random_rotations(rng, n):
    """Uniform random rotation matrices (Shoemake quaternion method)."""
    u1, u2, u3 = rng.random((3, n))
    q = np.stack([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                  np.sqrt(u1) * np.sin(2 * np.pi * u3), np.sqrt(u1) * np.cos(2 * np.pi * u3)], 1)
    w, x, y, z = q.T
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _frames_from_approach(rng, a):
    """Rotation matrices whose z column is the unit approach ``a`` (n,3), with uniform random roll."""
    n = len(a)
    helper = np.where(np.abs(a[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    x = np.cross(helper, a); x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(a, x)
    roll = rng.uniform(0, 2 * np.pi, n)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    xr, yr = c * x + s * y, -s * x + c * y
    return np.stack([xr, yr, a], axis=2)


def sample_poses(rng, n, rack_frac: float = 0.0):
    """Positions uniform in the workspace (and optionally oversampled over the rack box); rotations from
    the three families. Returns pos, R, family."""
    n_u, n_h = int(n * FAMILY_FRAC[0]), int(n * FAMILY_FRAC[1])
    n_v = n - n_u - n_h
    # family 0: uniform rotations, rejection-filtered so the approach axis never points up
    R_u = np.empty((0, 3, 3))
    while len(R_u) < n_u:
        R = _random_rotations(rng, 2 * (n_u - len(R_u)) + 16)
        R_u = np.concatenate([R_u, R[R[:, 2, 2] <= MAX_UP]])[:n_u]
    # family 1: approach z-component uniform in the horizontal band, azimuth uniform
    az = rng.uniform(0, 2 * np.pi, n_h); z = rng.uniform(-HORIZ_BAND, HORIZ_BAND, n_h)
    r = np.sqrt(1 - z * z)
    R_h = _frames_from_approach(rng, np.stack([r * np.cos(az), r * np.sin(az), z], 1))
    # family 2: approach within a cone around straight down (cos uniform in [-1, VERT_COS])
    az = rng.uniform(0, 2 * np.pi, n_v); z = rng.uniform(-1.0, VERT_COS, n_v)
    r = np.sqrt(np.clip(1 - z * z, 0, None))
    R_v = _frames_from_approach(rng, np.stack([r * np.cos(az), r * np.sin(az), z], 1))
    R = np.concatenate([R_u, R_h, R_v])
    fam = np.concatenate([np.zeros(n_u), np.ones(n_h), 2 * np.ones(n_v)]).astype(np.int8)
    n_rack = int(round(n * rack_frac))
    pos_ws = rng.uniform(POS_LO, POS_HI, (n - n_rack, 3))
    pos_rk = rng.uniform(RACK_LO, RACK_HI, (n_rack, 3)) if n_rack > 0 else np.empty((0, 3))
    pos = np.concatenate([pos_ws, pos_rk], axis=0)
    rng.shuffle(pos)
    perm = rng.permutation(n)
    return pos[perm], R[perm], fam[perm]


# ----------------------------------------------------------------------------- labelling
_ENV = None
_LIMITS = None
_CHECK_COLL = False
_N_RETRIES = 3


def _init_worker(check_collisions: bool = False, n_retries: int = 3):
    """Each process owns its MuJoCo model/data (MjData is not shareable across processes)."""
    global _ENV, _LIMITS, _CHECK_COLL, _N_RETRIES
    from dish_arrange.contracts import pose_to_mat
    from dish_arrange.env import DishArrangeEnv
    from dish_arrange.arrangement.demo_scene import full_loop_scene
    _CHECK_COLL = bool(check_collisions)
    _N_RETRIES = int(n_retries)
    _ENV = DishArrangeEnv(full_loop_scene())
    _ENV.reset(seed=0, randomize=False)
    if _CHECK_COLL:
        # Park dishes far away so forbidden_contacts checks arm self-collision + arm/hand vs table + rack only.
        for i, oid in enumerate(_ENV.object_ids):
            _ENV.set_object_T(oid, pose_to_mat(np.array([5.0 + 0.5 * i, 5.0, 0.5]), np.array([1.0, 0.0, 0.0, 0.0])))
    m = _ENV.model
    _LIMITS = m.jnt_range[[m.joint(j).id for j in ARM_JOINTS]].T


def _inside_margin(q, lo, hi):
    return bool(np.all(q - lo >= LIMIT_MARGIN) and np.all(hi - q >= LIMIT_MARGIN))


def _valid_q(q, lo, hi):
    if not _inside_margin(q, lo, hi):
        return False
    if not _CHECK_COLL:
        return True
    _ENV.set_arm_q(q)
    _ENV.set_gripper(0.02)
    tol = _ENV.contact_threshold()
    return not any(c["dist"] <= tol for c in _ENV.forbidden_contacts(None))


def _label_chunk(args):
    from dish_arrange.ik import solve_ik
    idx, pos, R = args
    lo, hi = _LIMITS
    m, d = _ENV.model, _ENV.data
    y = np.zeros(len(idx), np.int8); y_retry = np.zeros(len(idx), np.int8)
    for k in range(len(idx)):
        rng = np.random.default_rng(int(idx[k]))
        q, ok, _, _ = solve_ik(m, d, pos[k], target_mat=R[k], q0=HOME_Q, n_restarts=3, rng=rng)
        if ok and _valid_q(q, lo, hi):
            y[k] = y_retry[k] = 1
            continue
        # If first solve failed, hit a joint limit, or collided with self/table/rack, retry from random seeds
        # (mirrors planner_fixes.ik_goal) so y_retry says "a collision-free IK branch exists".
        if not ok and not _CHECK_COLL:
            continue
        for _ in range(_N_RETRIES):
            q_seed = rng.uniform(lo, hi) * 0.5 + HOME_Q * 0.5
            q2, ok2, _, _ = solve_ik(m, d, pos[k], target_mat=R[k], q0=q_seed, n_restarts=2, rng=rng)
            if ok2 and _valid_q(q2, lo, hi):
                y_retry[k] = 1
                break
    return idx, y, y_retry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--out", default="out/reach/labels.npz")
    ap.add_argument("--check-collisions", action="store_true",
                    help="require zero forbidden_contacts against robot self, table and rack")
    ap.add_argument("--retries", type=int, default=6, help="random IK retry seeds for y_retry")
    ap.add_argument("--rack-frac", type=float, default=0.0,
                    help="fraction of samples drawn in the RACK_V3 release box (e.g. 0.5)")
    a = ap.parse_args()
    if "SLURM_JOB_ID" not in os.environ:
        a.procs = min(a.procs, 8)   # login-node rule

    rng = np.random.default_rng(a.seed)
    pos, R, fam = sample_poses(rng, a.n, rack_frac=a.rack_frac)
    chunks = [(np.arange(i, min(i + a.chunk, a.n)), pos[i:i + a.chunk], R[i:i + a.chunk])
              for i in range(0, a.n, a.chunk)]
    y = np.zeros(a.n, np.int8); y_retry = np.zeros(a.n, np.int8)
    t0 = time.time(); done = 0
    with mp.get_context("fork").Pool(a.procs, initializer=_init_worker,
                                     initargs=(a.check_collisions, a.retries)) as pool:
        for idx, yy, yr in pool.imap_unordered(_label_chunk, chunks):
            y[idx], y_retry[idx] = yy, yr; done += len(idx)
            if done % (a.chunk * 40) == 0 or done == a.n:
                el = time.time() - t0
                print(f"{done}/{a.n}  {el:.0f}s  eta {el / done * (a.n - done):.0f}s  "
                      f"pos-rate strict {y.sum() / done:.3f} retry {y_retry.sum() / done:.3f}", flush=True)
    elapsed = time.time() - t0

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, pos=pos.astype(np.float32), rot=R.astype(np.float32), y=y,
                        y_retry=y_retry, family=fam)
    horiz = np.abs(R[:, 2, 2]) < HORIZ_BAND
    stats = {
        "n": a.n, "procs": a.procs, "seed": a.seed, "label_time_s": elapsed,
        "check_collisions": bool(a.check_collisions), "retries": a.retries, "rack_frac": a.rack_frac,
        "ms_per_label": 1000 * elapsed * a.procs / a.n, "limit_margin_rad": LIMIT_MARGIN,
        "pos_box": [POS_LO.tolist(), POS_HI.tolist()], "max_up": MAX_UP,
        "family_frac": FAMILY_FRAC, "family_counts": np.bincount(fam, minlength=3).tolist(),
        "positive_rate": float(y.mean()), "positive_rate_retry": float(y_retry.mean()),
        "positive_rate_by_family": [float(y[fam == f].mean()) for f in range(3)],
        "positive_rate_retry_by_family": [float(y_retry[fam == f].mean()) for f in range(3)],
        "positive_rate_near_horizontal": float(y[horiz].mean()), "n_near_horizontal": int(horiz.sum()),
    }
    with open(os.path.splitext(a.out)[0] + "_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print(f"positive rate (strict) {y.mean():.4f}   (with judge-style retries) {y_retry.mean():.4f}")


if __name__ == "__main__":
    main()
