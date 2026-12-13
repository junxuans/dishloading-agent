"""Scripted grasp families (the baseline until LNDF candidates are validated).

Two families, both expressed in the object frame (``Grasp.T_obj_tcp``):

* ``rim_pinch_grasps``: top-down pinch of the rim wall opposite the handle, one finger
  inside the cup and one outside. Approach straight down. Works for any width of cup,
  but can never place the object upside down: the grasp is rigid, so flipping the
  object flips the gripper too and the hand would end up under the rim.
* ``side_grasps``: fingers on opposite sides of the body, approach **horizontal**. A 180
  degree roll of the wrist about that horizontal axis turns the object upside down while
  the hand stays level with the grasp point, so one grasp serves upright and inverted
  placements. (A pitched approach does not work: rolling about a tilted axis only tips
  the object onto its side.)

Why the hand must be level, and what that costs (measured in the TCP frame, see
``scripts/demo_facing_down.py`` notes): with a horizontal approach the hand reaches 3.2 cm
below the approach axis, the wrist link 4.4 cm and the next link 5.6 cm. So at pickup the
grasp point must sit >= ``SIDE_GRASP_TCP_HEIGHT`` above the table, and at an inverted
release it sits ``H - h`` above the object's rim, which must clear the rack base by
``INVERT_MIN_ABOVE_GRASP``. Together: only objects taller than about 11.5 cm can be inverted
by this gripper with a rigid grasp. A 5 cm bowl cannot, whatever the grasp.

Conventions (``contracts.py``): object z up with the bottom at z = 0, handle along +y,
TCP z = approach, TCP y = closing axis.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..contracts import GRIPPER_OPEN, Grasp

JAW_WIDTH = 2 * GRIPPER_OPEN          # 0.08 m total opening
JAW_MARGIN = 0.006                    # body must leave at least this much total clearance
HANDLE_AZIMUTH_DEG = 90.0             # handle direction in the object frame (+y)
PAD_HALF = 0.0085                     # finger pad half-height along the object axis
SIDE_GRASP_TCP_HEIGHT = 0.08          # grasp point height at pickup: hand/wrist clear the table
INVERT_MIN_ABOVE_GRASP = 0.045        # (H - h) needed so the hand clears the rack base when inverted
SIDE_TCP_SETBACK = 0.006              # TCP this far from the body axis, toward the palm


def rim_geometry(asset):
    """(outer radius, wall thickness, rim height, handle azimuth deg or None)."""
    info = asset.meta.get("decomposer_info", {})
    if "radius" in asset.meta:                     # procedural simple_cup / bowl / plate
        radius = asset.meta["radius"]
        wall = asset.meta.get("wall", 0.004)
        rim_z = asset.height
        handle = HANDLE_AZIMUTH_DEG if asset.meta.get("handle", False) else None
    else:                                          # NDF mug
        radius = info.get("rim_outer_radius", asset.extents[0] / 2)
        wall = info.get("wall_thickness", 0.004)
        rim_z = info.get("rim_z", asset.height)
        handle = info.get("handle_dir_deg", HANDLE_AZIMUTH_DEG)
    return float(radius), float(wall), float(rim_z), handle


def body_diameter(asset) -> float:
    """Outer diameter of the body (excluding the handle)."""
    if "radius" in asset.meta:
        return 2.0 * float(asset.meta["radius"])
    info = asset.meta.get("decomposer_info", {})
    return 2.0 * float(info.get("rim_outer_radius", asset.extents[0] / 2))


def fits_jaw(asset) -> bool:
    return body_diameter(asset) + JAW_MARGIN <= JAW_WIDTH


def side_grasp_height(asset) -> Optional[float]:
    """TCP height of the side grasp, or None if the body is too wide or too short."""
    if not fits_jaw(asset):
        return None
    h = SIDE_GRASP_TCP_HEIGHT
    if h + PAD_HALF + 0.004 > float(asset.height):
        return None
    return h


def side_graspable(asset) -> bool:
    return side_grasp_height(asset) is not None


def invertible(asset) -> bool:
    """True if a side grasp exists that also clears the rack base when the object is upside down."""
    h = side_grasp_height(asset)
    return h is not None and float(asset.height) - h >= INVERT_MIN_ABOVE_GRASP


def hand_azimuth_obj(grasp: Grasp) -> Optional[float]:
    """Azimuth (rad, object frame) of the hand around the object, or None for a vertical approach."""
    a = grasp.T_obj_tcp[:3, 2]
    if np.linalg.norm(a[:2]) < 0.3:
        return None
    return float(np.arctan2(-a[1], -a[0]))


def _frame(point, y_axis, z_axis):
    y = np.asarray(y_axis, float); y /= np.linalg.norm(y)
    z = np.asarray(z_axis, float); z /= np.linalg.norm(z)
    x = np.cross(y, z)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = point
    return T


def rim_pinch_grasps(asset, object_id: str, depths=(0.025, 0.040), yaws_deg=(0.0, 25.0, -25.0)) -> List[Grasp]:
    """Top-down rim pinches opposite the handle, shallow and centred first."""
    radius, wall, rim_z, handle = rim_geometry(asset)
    base_deg = (handle if handle is not None else HANDLE_AZIMUTH_DEG) + 180.0
    out = []
    for depth in depths:
        d = min(depth, max(rim_z - 0.01, 0.006))
        for yaw in yaws_deg:
            ang = np.radians(base_deg + yaw)
            r_mid = radius - wall / 2
            point = np.array([r_mid * np.cos(ang), r_mid * np.sin(ang), rim_z - d])
            T = _frame(point, [np.cos(ang), np.sin(ang), 0.0], [0.0, 0.0, -1.0])
            name = "top_rim" + ("_deep" if d > 0.03 else "") + (f"_yaw{yaw:+.0f}" if yaw else "")
            out.append(Grasp(object_id=object_id, T_obj_tcp=T, width=GRIPPER_OPEN,
                             approach_dir_obj=np.array([0.0, 0.0, -1.0]),
                             score=1.0 - 0.1 * len(out), name=name))
    return out


def side_grasps(asset, object_id: str, hand_azimuths_deg: Optional[List[float]] = None) -> List[Grasp]:
    """Horizontal side grasps of the body at ``side_grasp_height``.

    ``hand_azimuths_deg`` is where the hand sits around the object (0 = +x, 90 = +y =
    handle). The fingers sit at +-90 degrees from the hand, so for a handled object the
    hand stays within +-30 degrees of the side opposite the handle.
    """
    h = side_grasp_height(asset)
    if h is None:
        return []
    radius, wall, rim_z, handle = rim_geometry(asset)
    if hand_azimuths_deg is None:
        opp = (handle if handle is not None else HANDLE_AZIMUTH_DEG) + 180.0
        if handle is not None:
            hand_azimuths_deg = [opp, opp + 30, opp - 30]
        else:
            hand_azimuths_deg = [opp + k * 45.0 for k in range(8)]
    out = []
    for i, az in enumerate(hand_azimuths_deg):
        a = np.radians(az)
        radial = np.array([np.cos(a), np.sin(a), 0.0])          # object axis -> hand
        approach = -radial                                        # hand -> object, horizontal
        tangent = np.array([-np.sin(a), np.cos(a), 0.0])        # closing axis
        # Both signs of the closing axis are the same physical pinch with the wrist rolled
        # 180 degrees; the wrist links are not symmetric, so one roll may clear the table
        # or a neighbour where the other does not.
        # TCP a little short of the body axis so the palm (3.7 cm behind the TCP) keeps
        # ~1 cm from the wall; the 17 mm pads still cover the widest point of the body.
        point = np.array([0.0, 0.0, h]) + SIDE_TCP_SETBACK * radial
        for roll, sign in (("a", 1.0), ("b", -1.0)):
            T = _frame(point, sign * tangent, approach)
            out.append(Grasp(object_id=object_id, T_obj_tcp=T, width=GRIPPER_OPEN,
                             approach_dir_obj=approach, score=2.0 - 0.1 * i,
                             name=f"side_az{az % 360:.0f}{roll}"))
    return out


def scripted_grasps(asset, object_id: str, n: int = 10) -> List[Grasp]:
    """Side grasps (when possible) followed by rim pinches, best first."""
    return (side_grasps(asset, object_id) + rim_pinch_grasps(asset, object_id))[:n]
