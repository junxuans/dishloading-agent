"""Five-dish dishwasher loading benchmark scenes (standard and unseen-shape suites).

Half-size lower dishwasher rack, open toward the robot, 8 cm tines (11 cm blocked the hand of a rolled
rim pinch at tine height; on 8 cm tines bowls at 130° and plates at 110° still settle face down, measured 2026-11-20); two held-out NDF mugs,
two 16 x 9 cm bowls, one 20 x 3 cm plate spawned on the free side of the table.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..rack import RackConfig
from ..scene import ObjectSpec, SceneConfig

RACK_V3 = RackConfig(n_slots=4, slot_spacing=0.17, slot_width=0.44, tine_height=0.08, tine_pitch=0.04,
                     rim_height=0.05, rim_open_front=True, pos=(0.45, -0.20, 0.0), yaw=0.0)

# NDF mug IDs that are NOT among Kirill's five demonstration mugs and load cleanly (decomposer ok).
HELD_OUT_MUGS = ["10c2b3ea", "10f6e090", "1305b926"]
DEMO_MUGS = ["128ecbc1", "162201df", "1a97f3c8", "1bc5d303", "edaf960f"]

BOWL = dict(radius=0.08, height=0.09)     # rim high enough for a horizontal rim grasp (wrist clears the table)
PLATE = dict(radius=0.10, height=0.03)
# 5 diverse held-out shape tuples for --varied-shapes generalization evaluation (none from DEMO_MUGS).
VARIED_SHAPES = [
    dict(mugs=["1038e4ea", "1305b926"], bowls=[(0.075, 0.085), (0.080, 0.090)], plates=[(0.095, 0.030)]),
    dict(mugs=["141f1db2", "159e56c1"], bowls=[(0.072, 0.082), (0.078, 0.092)], plates=[(0.105, 0.028)]),
    dict(mugs=["15bd6225", "17952a20"], bowls=[(0.076, 0.088), (0.080, 0.084)], plates=[(0.090, 0.035)]),
    dict(mugs=["1ae1ba5d", "1be6b2c8"], bowls=[(0.074, 0.095), (0.079, 0.086)], plates=[(0.110, 0.032)]),
    dict(mugs=["1dd8290a", "214dbcac"], bowls=[(0.077, 0.083), (0.073, 0.090)], plates=[(0.100, 0.026)]),
]
# +y side of the table, within ~0.7 m of the base (a horizontal-wrist handle pinch cannot reach further) and
# >= 0.25 m from the rack so the wrist does not sweep it on the descent. Handles face +y (away from the rack).
SPAWN_REGION = (0.12, 0.64, 0.12, 0.66)
SPAWN_YAW = (-0.6, 0.6)


def full_loop_scene(n_mugs: int = 2, n_bowls: int = 2, n_plates: int = 1,
                    mug_ids: Optional[List[str]] = None, rack: RackConfig = RACK_V3,
                    bowl_specs: Optional[List[tuple]] = None,
                    plate_specs: Optional[List[tuple]] = None) -> SceneConfig:
    mug_ids = list(mug_ids or HELD_OUT_MUGS)
    objs = [ObjectSpec(f"mug_{i}", "ndf_mug", mug_id=mug_ids[i % len(mug_ids)]) for i in range(n_mugs)]
    if bowl_specs:
        objs += [ObjectSpec(f"bowl_{i}", "bowl", radius=bowl_specs[i % len(bowl_specs)][0],
                            height=bowl_specs[i % len(bowl_specs)][1]) for i in range(n_bowls)]
    else:
        objs += [ObjectSpec(f"bowl_{i}", "bowl", **BOWL) for i in range(n_bowls)]
    if plate_specs:
        objs += [ObjectSpec(f"plate_{i}", "plate", radius=plate_specs[i % len(plate_specs)][0],
                            height=plate_specs[i % len(plate_specs)][1]) for i in range(n_plates)]
    else:
        objs += [ObjectSpec(f"plate_{i}", "plate", **PLATE) for i in range(n_plates)]
    return SceneConfig(objects=objs, rack=rack, spawn_region=SPAWN_REGION, spawn_min_gap=0.02,
                       spawn_yaw_range=SPAWN_YAW)


def varied_shape_scene(seed: int, n_mugs: int = 2, n_bowls: int = 2, n_plates: int = 1,
                       rack: RackConfig = RACK_V3) -> SceneConfig:
    preset = VARIED_SHAPES[int(seed) % len(VARIED_SHAPES)]
    return full_loop_scene(n_mugs=n_mugs, n_bowls=n_bowls, n_plates=n_plates,
                           mug_ids=preset["mugs"], rack=rack,
                           bowl_specs=preset["bowls"], plate_specs=preset["plates"])


# Staging grid on the free side of the table (x, y): the rack spans y <= 0.143, so every spot keeps a
# 20 cm dish clear of the rack edge, and every spot is within 0.66 m of the base. Mugs need a horizontal
# wrist at pickup, so they take the near spots; bowls and plates are pinched from above and may sit further
# out. Random spawning (``env.reset(seed)``) cannot pack five 16-20 cm dishes into the reachable area, so
# the demo stages them on this grid with a per-seed jitter. Mug yaw is kept in [0.1, 0.7] rad: the handle
# stays on the +y (free) side and the handle-pinch approach keeps a non-negative x component (a pinch that
# approaches back toward the base has no IK, agent B2 2026-11-20).
# a horizontal-wrist handle pinch has pickup IK only within ~0.45 m of the base (mugs-only run 2026-11-20:
# mugs staged at 0.50-0.54 m had no candidates), so the two mug spots are the nearest ones
STAGE_SPOTS = [(0.18, 0.30), (0.38, 0.24), (0.22, 0.52), (0.44, 0.47), (0.62, 0.30)]
NEAR_SPOTS = [0, 1]              # 0.35 m and 0.45 m from the base: the mug spots
LAST_SPOT = 4                    # 0.69 m out: only when the other four are taken


def stage_objects(env, seed: int = 0, jitter: float = 0.012, settle_steps: int = 300) -> dict:
    """Teleport the scene's objects onto ``STAGE_SPOTS`` (mugs on near spots, handles toward +y), settle,
    and return {object_id: distance from the base}. Call after ``env.reset(seed, randomize=False)``."""
    from ..contracts import euler_xyz_to_quat, pose_to_mat
    rng = np.random.default_rng(1000 + seed)
    ids = list(env.object_ids)
    mugs = [o for o in ids if env.assets[o].kind == "ndf_mug"]
    others = [o for o in ids if o not in mugs]
    near = [int(k) for k in rng.permutation(NEAR_SPOTS)]
    far = [int(k) for k in rng.permutation(len(STAGE_SPOTS)) if k not in NEAR_SPOTS and k != LAST_SPOT] + [LAST_SPOT]
    spots = {}
    for o in mugs:
        spots[o] = near.pop(0)
    rest = near + far
    for o in others:
        spots[o] = rest.pop(0)
    out = {}
    for o, k in spots.items():
        x, y = STAGE_SPOTS[k]
        x += rng.uniform(-jitter, jitter); y += rng.uniform(-jitter, jitter)
        yaw = rng.uniform(0.1, 0.7) if o in mugs else rng.uniform(-np.pi, np.pi)
        env.set_object_T(o, pose_to_mat(np.array([x, y, 0.003]), euler_xyz_to_quat(0.0, 0.0, yaw)))
        out[o] = float(np.hypot(x, y))
    env.settle(settle_steps)
    return out
