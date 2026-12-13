"""Final-configuration and placement-checker module.

Contract (see ``dish_arrange/contracts.py``):

    propose_placements(env, object_id, n=10) -> list[Placement]
    propose_arrangements(env, object_ids, n=10, mode="joint") -> list[Arrangement]

Provides:
* **Orientation policy** (``target_orientation``, ``policy.py``): open containers
  (tall cups/mugs) stand inverted when rigidly flippable (height > ~12.5 cm); bowls
  and plates lean against the rack wires.
* **Yaw alignment**: orients each dish so the hand approach side faces the open rack
  front toward the robot base.
* **Five lightweight physical checkers** (``scoring.py``, ``geometry.py``,
  ``orientation.py``, ``rest_model.py``, ``reach.py``, ``agentic/checkers.py``)
  for closed-loop checker-assisted robot agents.
"""
from __future__ import annotations

from itertools import permutations
from typing import Dict, List

import numpy as np

from ..contracts import Arrangement, Placement

INVERT_KINDS = ("simple_cup", "ndf_mug", "bowl")   # open containers: face down when graspable


def target_orientation(env, object_id: str) -> str:
    """'inverted' for open containers the gripper can flip (side grasp + rack clearance), else 'upright'.

    The geometric test lives in ``grasp.scripted.invertible``: body narrower than the jaw and
    tall enough that the hand clears both the table at pickup and the rack base at release.
    """
    from ..grasp.scripted import invertible

    asset = env.assets[object_id]
    if asset.kind in INVERT_KINDS and invertible(asset):
        return "inverted"
    return "upright"


def _facing_yaw(hand_azimuth_obj: float, orientation: str, target_angle: float) -> float:
    """Yaw about the object's own z so that the hand side of the object (azimuth
    ``hand_azimuth_obj`` in the object frame) points along ``target_angle`` in the rack frame.

    upright:  R_z(yaw) maps azimuth a to a + yaw.
    inverted: R_x(pi) R_z(yaw) maps azimuth a to -(a + yaw).
    """
    if orientation == "upright":
        return target_angle - hand_azimuth_obj
    return -target_angle - hand_azimuth_obj


def slot_poses_for(env, object_id: str) -> Dict[str, np.ndarray]:
    """Rack slot -> world object pose (4x4) with this object's orientation and yaw.

    The object is turned so the hand side of its best grasp points along the rack's -x
    axis, the open approach side (no tine row there, and the robot is on that side for
    the default rack). For a vertical-approach grasp (rim pinch) the side opposite the
    handle is used instead, so the handle points away from the robot.
    """
    from ..grasp import propose_grasps
    from ..grasp.scripted import hand_azimuth_obj

    orientation = target_orientation(env, object_id)
    best = propose_grasps(env, object_id, n=1)
    az = hand_azimuth_obj(best[0]) if best else None
    if az is None:
        az = -np.pi / 2                       # object -y: opposite the handle
    yaw = _facing_yaw(az, orientation, np.pi)  # rack -x
    poses = env.rack_slot_poses(object_id, orientation=orientation, yaw_in_rack=yaw)
    # Sanity: the hand direction in world must point along rack -x.
    rack_minus_x = env.T_world_rack()[:3, :3] @ np.array([-1.0, 0.0, 0.0])
    T0 = next(iter(poses.values()))
    hand_dir = T0[:3, :3] @ np.array([np.cos(az), np.sin(az), 0.0])
    assert float(np.dot(hand_dir, rack_minus_x)) > 0.99, (hand_dir, rack_minus_x)
    return poses


def propose_placements(env, object_id: str, n: int = 10) -> List[Placement]:
    """Candidate rack poses for one object, lowest (placeholder) energy first."""
    here = env.get_object_pose(object_id)[0][:2]
    out = []
    for name, T in slot_poses_for(env, object_id).items():
        dist = float(np.linalg.norm(T[:2, 3] - here))
        out.append(Placement(object_id=object_id, T_world_obj=T, slot=name, energy=dist))
    out.sort(key=lambda p: p.energy)
    return out[:n]


def propose_arrangements(env, object_ids: List[str], n: int = 10, mode: str = "joint") -> List[Arrangement]:
    """Ranked complete arrangements for ``object_ids``; ``mode`` is "joint" or "greedy".

    Joint: every assignment of distinct slots, ranked by summed travel distance.
    Greedy: each object in the given order takes the nearest slot still free.
    """
    tables = {oid: slot_poses_for(env, oid) for oid in object_ids}
    names = list(next(iter(tables.values())).keys())

    def placement(oid, name):
        here = env.get_object_pose(oid)[0][:2]
        T = tables[oid][name]
        dist = float(np.linalg.norm(T[:2, 3] - here))
        return Placement(object_id=oid, T_world_obj=T, slot=name, energy=dist), dist

    if mode == "greedy":
        taken, placements, energy = set(), [], 0.0
        for oid in object_ids:
            choices = sorted((placement(oid, nm) for nm in names if nm not in taken), key=lambda t: t[1])
            if not choices:
                break
            made, dist = choices[0]
            taken.add(made.slot)
            placements.append(made)
            energy += dist
        return [Arrangement(placements=placements, energy=energy, order=list(object_ids))]

    # Execution order: objects whose best grasp is reachable and collision-free right now go
    # first; a neighbour that blocks the hand side of another object is thereby moved out of
    # the way before that object is attempted. (The coordinator still tries both orders for
    # two objects.)
    from ..grasp import propose_grasps

    def accessibility(oid):
        best = propose_grasps(env, oid, n=1)
        return best[0].score if best else -1e9

    order = sorted(object_ids, key=accessibility, reverse=True)

    rows = []
    for chosen in permutations(names, len(object_ids)):
        placements, energy = [], 0.0
        for oid, name in zip(object_ids, chosen):
            made, dist = placement(oid, name)
            placements.append(made)
            energy += dist
        rows.append(Arrangement(placements=placements, energy=energy, order=list(order)))
    rows.sort(key=lambda r: r.energy)
    return rows[:n]
