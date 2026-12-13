"""Grasping module (category-level LNDF transfer, geometric recognition, and baselines).

Contract (see ``dish_arrange/contracts.py``):

    propose_grasps(env, object_id, n=10, *, category=None, mode=None, method=None, seed=0, exclude=None)
        -> list[Grasp]

Each ``Grasp`` carries ``T_obj_tcp`` (the ``tcp`` site pose expressed in the object
frame), the per-finger ``width`` to open to before closing, the approach direction in
the object frame, and a ``score`` (higher is better). The list is sorted best first.
The same ``T_obj_tcp`` is reused at placement, so ``T_world_tcp = T_world_obj @ T_obj_tcp``
must be a pose the planner can reach at both the pickup and the target pose.

Select the observation source with ``GRASP_MODE`` / ``mode`` or choose an explicit
grasp generator via ``method``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from ..contracts import Grasp, pose_to_mat

# "simulator": LNDF with exact pose and full cloud.
# "camera": LNDF with RGB-D depth and recognized upright mugs and bowls.
# "simulator_recognition": camera category with simulator cloud and pose.
# "scripted": geometry baseline.
GRASP_MODE = "simulator"
LNDF_STARTS = 10
LNDF_ITERATIONS = 150
LNDF_QUERIES = 1000
LNDF_DEMO_INITIALIZATION = True
_ASSET_CATEGORIES = {"ndf_mug": "mug", "utensil_mug": "mug", "bowl": "bowl", "utensil_bowl": "bowl"}

MODES = ("simulator", "simulator_recognition", "camera", "scripted")
METHODS = ("manual", "manual_camera", "lndf", "heuristic", "scripted", "auto")


def propose_grasps(env, object_id: str, n: int = 10, *, category: str | None = None,
                   mode: str | None = None, method: str | None = None,
                   seed: int = 0, exclude=None) -> List[Grasp]:
    """Return up to ``n`` candidates, ordered best first, without moving the scene.

    ``category`` selects the mug or bowl demonstrations and camera pose model. Existing
    callers can omit it. Camera mode recognizes each separated dish from depth and treats
    an explicit category as a check; simulator mode uses asset kind. Pass ``mode="camera"``
    for recognized category + measured geometry, or ``mode="simulator_recognition"`` for
    camera category with simulator cloud and pose.

    ``method`` (default ``None``: use ``mode`` / ``GRASP_MODE``) selects an explicit source:
      * ``"manual"`` / ``"manual_camera"``: manual-demo LNDF (``manual_lndf.py``) with the
        simulator cloud / with camera perception (mugs and bowls only);
      * ``"lndf"``: size-normalized rim-pinch LNDF on catalog utensils from the cameras
        (``lndf.py``); falls back to ``"heuristic"`` when the LNDF environment is missing;
      * ``"heuristic"``: point-cloud rim pinch (circle fit, no learning; ``heuristic.py``);
      * ``"scripted"``: the scripted families in ``scripted.py``;
      * ``"auto"``: catalog utensils -> ``"lndf"``, everything else -> ``"scripted"``.
    ``seed`` selects a new LNDF round and ``exclude`` lists ``T_obj_tcp`` that already failed;
    both apply to ``"lndf"`` and ``"heuristic"`` only.
    """
    if n <= 0:
        return []
    if method is not None:
        return _by_method(env, object_id, n, method, category=category, seed=seed, exclude=exclude)
    resolved_mode = GRASP_MODE if mode is None else mode
    if resolved_mode not in MODES:
        raise ValueError(f"Unknown mode {resolved_mode!r}; use {', '.join(MODES)}")
    return _by_mode(env, object_id, n, resolved_mode, category)


def _by_method(env, object_id, n, method, *, category, seed, exclude) -> List[Grasp]:
    if method not in METHODS:
        raise ValueError(f"unknown grasp method {method!r}; use one of {METHODS}")
    if method in ("manual", "manual_camera"):
        return _by_mode(env, object_id, n, "simulator" if method == "manual" else "camera",
                        category, strict=True)
    asset = env.assets[object_id]
    if method == "auto":
        method = "lndf" if "category" in asset.meta and "wall_normal" in asset.meta else "scripted"
    if method == "lndf":
        from . import lndf
        try:
            return lndf.lndf_grasps(env, object_id, n=n, seed=seed, exclude=exclude)
        except RuntimeError as e:
            if "environment missing" not in str(e):
                raise
            import warnings
            warnings.warn(f"LNDF unavailable ({e}); using the rim heuristic")
            method = "heuristic"
    if method == "heuristic":
        from .heuristic import heuristic_grasps
        return heuristic_grasps(env, object_id, n=n, exclude=exclude)
    return _propose_scripted(env, object_id, n)


def _by_mode(env, object_id, n, mode, category, strict=False) -> List[Grasp]:
    """``GRASP_MODE`` / ``mode`` dispatch. ``strict`` never falls back to scripted."""
    if category is not None and category not in {"mug", "bowl"}:
        raise ValueError(f"Unknown grasp category {category!r}; use mug or bowl")
    inferred_category = category is None
    if mode in {"simulator", "scripted"} or strict:
        asset = env.assets[object_id]
        inferred = _ASSET_CATEGORIES.get(asset.kind)
        if strict and inferred is None and asset.meta.get("category") in ("mug", "bowl"):
            inferred = asset.meta["category"]  # catalog utensils (kind "utensil") for comparisons
        if category is not None and category != inferred:
            raise ValueError(f"Grasp category {category!r} does not match asset kind {asset.kind!r}")
        if mode in {"simulator", "scripted"}:
            category = inferred if inferred_category else category
        elif strict and category is None:
            category = inferred
        if strict and category is None:
            raise ValueError(f"Manual LNDF covers mugs and bowls, not asset kind {asset.kind!r}")
    if mode in {"camera", "simulator_recognition"} or (mode == "simulator" and category):
        from .manual_lndf import BOWL_DEMO_DIR, propose_manual_grasps

        # Stock procedural demos also run on checkouts without generated bowl data.
        if (not strict and mode == "simulator" and inferred_category and category == "bowl"
                and not any(BOWL_DEMO_DIR.glob("grasp_demo_*.npz"))):
            return _propose_scripted(env, object_id, n)

        return propose_manual_grasps(
            env, object_id, n, category=category, mode=mode, starts=LNDF_STARTS,
            iterations=LNDF_ITERATIONS, queries=LNDF_QUERIES,
            demo_initialization=LNDF_DEMO_INITIALIZATION,
        )
    return _propose_scripted(env, object_id, n)


def _propose_scripted(env, object_id: str, n: int) -> List[Grasp]:
    """Geometry baseline with the original scripted candidate ranking."""
    from ..contracts import GRIPPER_OPEN, HOME_Q, mat_to_quat
    from ..ik import solve_ik
    from .scripted import scripted_grasps

    grasps = scripted_grasps(env.assets[object_id], object_id, n=max(n, 20))
    T_world_obj = env.T_world_obj(object_id)
    state = env.get_state()
    try:
        for g in grasps:
            T = g.tcp_in_world(T_world_obj)
            T_pre = T.copy()
            T_pre[2, 3] += 0.10
            cost = 0.0
            for Ti in (T, T_pre):
                q, ok, _, _ = solve_ik(env.model, env.data, Ti[:3, 3], target_quat=mat_to_quat(Ti[:3, :3]),
                                       q0=HOME_Q, n_restarts=3)
                cost += 0.05 * float(np.linalg.norm(q - HOME_Q))
                if not ok:
                    cost += 10.0
                    continue
                env.set_arm_q(q)
                env.set_gripper(GRIPPER_OPEN)
                hits = {(c["body1"], c["body2"]) for c in env.forbidden_contacts(None) if c["dist"] <= 1e-3}
                cost += 3.0 * len(hits)
            g.score -= cost
    finally:
        env.set_state(state)
    grasps.sort(key=lambda g: -g.score)
    return grasps[:n]


def pose_from_demo(demo_name: str | Path) -> dict:
    """Load a demo's poses and mesh identity without creating a simulation.

    Accept a filename/stem (``grasp_demo_<shapenet_id>_<index>[.npz]``),
    an ID (``<shapenet_id>_<index>``), or an explicit path. Bare names are
    resolved in ``LNDF/demonstrations`` relative to the repo,
    independent of the working directory.

    Return a dict with ``obj_pose_world`` (T_world_obj), ``ee_pose_world``
    (T_world_tcp), ``T_obj_tcp``, ``shapenet_id`` (str), and ``mesh_scale``
    (float). All three poses are float64 4x4 transforms in meters, matching
    ``Grasp`` / ``Placement``.
    """
    path = Path(demo_name).expanduser()
    if not path.suffix:
        path = path.with_suffix(".npz")
    if path.parent == Path("."):
        if not path.name.startswith("grasp_demo_"):
            path = path.with_name(f"grasp_demo_{path.name}")
        path = Path(__file__).resolve().parents[2] / "LNDF/demonstrations" / path

    def transform(data, key):
        pose = np.asarray(data[key], dtype=np.float64)
        if (pose.shape != (7,) or not np.isfinite(pose).all()
                or np.linalg.norm(pose[3:]) < 1e-12):
            raise ValueError(f"{path}: {key} must be finite xyz+xyzw with a nonzero quaternion")
        return pose_to_mat(pose[:3], pose[[6, 3, 4, 5]])

    with np.load(path, allow_pickle=False) as data:
        T_world_obj = transform(data, "obj_pose_world")
        T_world_tcp = transform(data, "ee_pose_world")
        return dict(obj_pose_world=T_world_obj, ee_pose_world=T_world_tcp,
                    T_obj_tcp=np.linalg.inv(T_world_obj) @ T_world_tcp,
                    shapenet_id=str(data["shapenet_id"].item()),
                    mesh_scale=float(data["mesh_scale"].item()))
