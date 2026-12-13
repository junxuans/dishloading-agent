"""Joint-space RRT-Connect for the Franka FR3.

``rrt_connect`` does not know about mugs, racks, or obstacles. It grows two trees
in the 7 arm joints and asks the caller whether a joint segment is blocked.
``plan_to_config`` is the adapter for any ``DishArrangeEnv``: it teleports the arm
(and, when a mug is carried, the mug) and treats ``env.forbidden_contacts`` as the
collision check. The env state is restored when planning returns.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import ARM_JOINTS, MotionResult

DIST_TOL = 1e-3


class Tree:
    """One RRT tree. Nodes are (7,) joint vectors; parents[i] is the index of the parent, or -1."""

    def __init__(self, root: np.ndarray):
        self.nodes: List[np.ndarray] = [np.asarray(root, dtype=np.float64).copy()]
        self.parents: List[int] = [-1]

    def nearest(self, q: np.ndarray) -> int:
        return int(np.argmin([np.linalg.norm(node - q) for node in self.nodes]))

    def add(self, q: np.ndarray, parent: int) -> int:
        self.nodes.append(np.asarray(q, dtype=np.float64).copy())
        self.parents.append(parent)
        return len(self.nodes) - 1

    def path_to(self, idx: int) -> List[np.ndarray]:
        chain = []
        while idx >= 0:
            chain.append(self.nodes[idx])
            idx = self.parents[idx]
        chain.reverse()
        return chain


def steer(q_from: np.ndarray, q_to: np.ndarray, step: float) -> np.ndarray:
    """Point at most ``step`` radians from ``q_from`` toward ``q_to``."""
    delta = q_to - q_from
    dist = float(np.linalg.norm(delta))
    if dist <= step or dist < 1e-12:
        return q_to.copy()
    return q_from + step * delta / dist


def extend(tree: Tree, q_target: np.ndarray, step: float, segment_blocked) -> Optional[Tuple[str, int]]:
    """Add one step toward ``q_target``. None if that segment collides.

    The whole segment is checked, not only the new sample, so a thin obstacle
    cannot sit between two free configurations.
    """
    parent = tree.nearest(q_target)
    q_new = steer(tree.nodes[parent], q_target, step)
    if segment_blocked(tree.nodes[parent], q_new):
        return None
    idx = tree.add(q_new, parent)
    status = "reached" if float(np.linalg.norm(q_new - q_target)) <= 1e-8 else "advanced"
    return status, idx


def connect(tree: Tree, q_target: np.ndarray, step: float, segment_blocked) -> Tuple[str, Optional[int]]:
    """Step toward ``q_target`` until a collision or the target is reached."""
    last = None
    while True:
        result = extend(tree, q_target, step, segment_blocked)
        if result is None:
            return "trapped", last
        status, last = result
        if status == "reached":
            return "reached", last


def joint_limits(model) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper limits for the 7 arm joints. Unlimited joints fall back to +/- pi."""
    lo, hi = [], []
    for name in ARM_JOINTS:
        jid = model.joint(name).id
        if model.jnt_limited[jid]:
            lo.append(model.jnt_range[jid, 0])
            hi.append(model.jnt_range[jid, 1])
        else:
            lo.append(-np.pi)
            hi.append(np.pi)
    return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


def densify_path(path: Sequence[np.ndarray], step: float) -> np.ndarray:
    """Resample so consecutive waypoints are at most ``step`` radians apart."""
    out = [np.asarray(path[0], dtype=np.float64)]
    for a, b in zip(path[:-1], path[1:]):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        for i in range(1, n + 1):
            out.append(a + (b - a) * (i / n))
    return np.stack(out)


def shortcut_path(path: Sequence[np.ndarray], segment_blocked, rng: np.random.Generator,
                  attempts: int) -> List[np.ndarray]:
    """Drop waypoints when the straight joint segment between two of them is free."""
    path = [np.asarray(q, dtype=np.float64).copy() for q in path]
    for _ in range(attempts):
        if len(path) < 3:
            break
        i, j = sorted(int(x) for x in rng.choice(len(path), size=2, replace=False))
        if j <= i + 1:
            continue
        if not segment_blocked(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def rrt_connect(q_start, q_goal, segment_blocked, lo, hi, *, step: float = 0.2,
                max_iter: int = 2000, rng: Optional[np.random.Generator] = None):
    """Bidirectional RRT in joint space.

    ``segment_blocked(qa, qb)`` is True when the straight joint segment collides.
    It is the only environment-specific piece: joint limits and the two endpoints
    are plain arrays. Returns ``(path, info)`` or ``(None, info)`` if the budget runs out.
    ``path`` is an (N, 7) array from ``q_start`` to ``q_goal``.
    """
    rng = rng or np.random.default_rng(0)
    q_start = np.asarray(q_start, dtype=np.float64)
    q_goal = np.asarray(q_goal, dtype=np.float64)
    start_tree, goal_tree = Tree(q_start), Tree(q_goal)
    forward, backward = start_tree, goal_tree
    forward_is_start = True
    info = dict(iterations=0, nodes=2)

    for it in range(max_iter):
        info["iterations"] = it + 1
        extended = extend(forward, rng.uniform(lo, hi), step, segment_blocked)
        if extended is not None:
            _, new_idx = extended
            status, other_idx = connect(backward, forward.nodes[new_idx], step, segment_blocked)
            if status == "reached":
                if forward_is_start:
                    chain = forward.path_to(new_idx) + list(reversed(backward.path_to(other_idx)))
                else:
                    chain = backward.path_to(other_idx) + list(reversed(forward.path_to(new_idx)))
                kept = [chain[0]]
                for q in chain[1:]:
                    if float(np.linalg.norm(q - kept[-1])) > 1e-8:
                        kept.append(q)
                info["nodes"] = len(start_tree.nodes) + len(goal_tree.nodes)
                return np.stack(kept), info
        forward, backward = backward, forward
        forward_is_start = not forward_is_start
        info["nodes"] = len(start_tree.nodes) + len(goal_tree.nodes)
    return None, info


def plan_to_config(env, q_goal, q_start=None, *, held_object: Optional[str] = None,
                   T_obj_tcp: Optional[np.ndarray] = None, gripper: float = 0.0,
                   step: float = 0.2, check_step: float = 0.05, max_iter: int = 2500,
                   seed: int = 0, shortcut_attempts: int = 100, strict: bool = False) -> MotionResult:
    """Plan a collision-free joint path on ``env`` from the current (or given) arm pose to ``q_goal``.

    Works for whatever is currently in the scene: extra mugs, a rack, static
    ``obstacle_*`` bodies. When ``held_object`` is set, that body is carried rigidly
    by ``T_obj_tcp`` (TCP pose in the object frame, same convention as ``Grasp.T_obj_tcp``).
    Collision is ``env.forbidden_contacts`` (``strict`` also forbids finger-object contacts,
    for motions that are not the grasp itself); contacts closer than ``env.contact_threshold()``
    count, so wrapping the call in ``env.collision_margin_ctx(m)`` plans with ``m`` clearance.
    Planning teleports, then restores ``env``.
    """
    state = env.get_state()
    rng = np.random.default_rng(seed)
    tol = env.contact_threshold() if hasattr(env, "contact_threshold") else DIST_TOL
    try:
        env.set_gripper(gripper)
        q_start = env.arm_q if q_start is None else np.asarray(q_start, dtype=np.float64)
        q_goal = np.asarray(q_goal, dtype=np.float64)
        lo, hi = joint_limits(env.model)

        def blocked(q) -> bool:
            env.set_arm_q(q)
            if held_object is not None:
                env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
            return any(c["dist"] <= tol for c in env.forbidden_contacts(held_object, strict=strict))

        def segment_blocked(qa, qb) -> bool:
            start = np.asarray(qa, dtype=np.float64)
            delta = np.asarray(qb, dtype=np.float64) - start
            n = max(1, int(np.ceil(float(np.linalg.norm(delta)) / check_step)))
            for i in range(1, n + 1):
                if blocked(start + delta * (i / n)):
                    return True
            return False

        if blocked(q_start):
            return MotionResult(status="collision", reason="start configuration is in collision",
                                phase="transport")
        if blocked(q_goal):
            return MotionResult(status="collision", reason="goal configuration is in collision",
                                phase="transport")
        raw, info = rrt_connect(q_start, q_goal, segment_blocked, lo, hi,
                                step=step, max_iter=max_iter, rng=rng)
        if raw is None:
            return MotionResult(status="unreachable",
                                reason=f"rrt gave up after {info['iterations']} iterations",
                                phase="transport", extra=info)
        smoothed = shortcut_path(raw, segment_blocked, rng, shortcut_attempts)
        path = densify_path(smoothed, check_step)
        info["waypoints"] = len(smoothed)
        info["samples"] = int(len(path))
        return MotionResult(
            status="success",
            joint_traj=path,
            gripper_cmds=np.full(len(path), gripper, dtype=np.float64),
            phase="transport",
            extra=info,
        )
    finally:
        env.set_state(state)
