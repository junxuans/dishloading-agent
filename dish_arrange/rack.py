"""Parametric dishwasher-style wire rack.

The rack is a static body named "rack". Its frame: origin at the base center on
the table (z=0), z up. Slots are laid out along the rack's +y axis between rows
of vertical tines; a mug rests on the base wire grid inside a slot. `slot_spacing`
is the evaluation knob the proposal calls "changed rack spacing".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .contracts import euler_xyz_to_quat, pose_to_mat, quat_mul


@dataclass
class RackConfig:
    n_slots: int = 3
    slot_spacing: float = 0.17        # pitch between tine rows along rack +y
    slot_width: float = 0.24          # rack inner width along rack x
    tine_height: float = 0.06
    tine_pitch: float = 0.04          # spacing of tines along x within a row
    wire_radius: float = 0.0025
    base_height: float = 0.02         # base grid height above the table (feet)
    grid_pitch: float = 0.03
    rim_height: float = 0.05          # height of the surrounding tray rim
    rim_open_front: bool = False      # no rim bar on the -x side (the robot's side), like a pulled-out rack
    pos: Tuple[float, float, float] = (0.55, -0.38, 0.0)   # world position of rack origin
    yaw: float = 0.0                  # rotation about world z
    rgba: Tuple[float, float, float, float] = (0.55, 0.57, 0.6, 1.0)

    @property
    def length(self) -> float:        # along rack y
        return self.n_slots * self.slot_spacing + 2 * self.wire_radius

    @property
    def quat(self) -> np.ndarray:
        return euler_xyz_to_quat(0.0, 0.0, self.yaw)

    def T_world_rack(self) -> np.ndarray:
        return pose_to_mat(self.pos, self.quat)


def rack_body_xml(cfg: RackConfig) -> str:
    """MJCF <body> for the rack (static, no joint)."""
    r = cfg.wire_radius
    W, L = cfg.slot_width, cfg.length
    zb = cfg.base_height
    rgba = " ".join(f"{c:.3f}" for c in cfg.rgba)
    g: List[str] = []

    def cyl(name, p0, p1):
        """Capsule-ish wire between two points (cylinder with fromto)."""
        g.append(f'<geom class="rack" name="{name}" type="cylinder" size="{r:.4f}" '
                 f'fromto="{p0[0]:.4f} {p0[1]:.4f} {p0[2]:.4f} {p1[0]:.4f} {p1[1]:.4f} {p1[2]:.4f}" rgba="{rgba}"/>')

    # Base grid: bars along x at y pitch, bars along y at x pitch.
    ny = int(round(L / cfg.grid_pitch))
    for i in range(ny + 1):
        y = -L / 2 + i * L / ny
        cyl(f"rack_bx{i}", (-W / 2, y, zb), (W / 2, y, zb))
    nx = int(round(W / cfg.grid_pitch))
    for i in range(nx + 1):
        x = -W / 2 + i * W / nx
        cyl(f"rack_by{i}", (x, -L / 2, zb), (x, L / 2, zb))
    # Feet at corners.
    for k, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        cyl(f"rack_foot{k}", (sx * W / 2, sy * L / 2, 0.0), (sx * W / 2, sy * L / 2, zb))
    # Rim: corner posts + top bars around the perimeter (rim_height <= 0: open tray, no rim).
    if cfg.rim_height > 0:
        zt = zb + cfg.rim_height
        for k, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
            cyl(f"rack_post{k}", (sx * W / 2, sy * L / 2, zb), (sx * W / 2, sy * L / 2, zt))
        cyl("rack_rim0", (-W / 2, -L / 2, zt), (W / 2, -L / 2, zt))
        cyl("rack_rim1", (-W / 2, L / 2, zt), (W / 2, L / 2, zt))
        if not cfg.rim_open_front:
            cyl("rack_rim2", (-W / 2, -L / 2, zt), (-W / 2, L / 2, zt))
        cyl("rack_rim3", (W / 2, -L / 2, zt), (W / 2, L / 2, zt))
    # Tine rows at the slot boundaries (interior rows only; rim bars bound the ends).
    nt = int(round(W / cfg.tine_pitch))
    for k in range(1, cfg.n_slots):
        y = -L / 2 + r + k * cfg.slot_spacing
        for i in range(nt + 1):
            x = -W / 2 + i * W / nt
            cyl(f"rack_tine{k}_{i}", (x, y, zb), (x, y, zb + cfg.tine_height))
    pos = " ".join(f"{v:.4f}" for v in cfg.pos)
    q = cfg.quat
    body = [f'<body name="rack" pos="{pos}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">',
            f'  <site name="rack_origin" pos="0 0 0" size="0.004" rgba="0 0 1 0.5" group="4"/>']
    body += ["  " + line for line in g]
    body.append("</body>")
    return "\n".join(body)


def slot_centers_rack(cfg: RackConfig) -> List[np.ndarray]:
    """Slot center positions (on the base wires) in the rack frame."""
    L = cfg.length
    out = []
    for k in range(cfg.n_slots):
        y = -L / 2 + cfg.wire_radius + (k + 0.5) * cfg.slot_spacing
        out.append(np.array([0.0, y, cfg.base_height + cfg.wire_radius]))
    return out


def slot_target_poses(cfg: RackConfig, object_height: float, orientation: str = "upright",
                      yaw_in_rack: float = 0.0) -> Dict[str, np.ndarray]:
    """World-frame target object poses (4x4) for each slot.

    orientation: "upright" (object sits on its bottom) or "inverted" (rim down,
    as in a real dishwasher; the object origin is then at the top).
    yaw_in_rack: rotation of the object about its own z (e.g. to turn the handle).
    """
    T_wr = cfg.T_world_rack()
    poses = {}
    for k, c in enumerate(slot_centers_rack(cfg)):
        if orientation == "upright":
            q = euler_xyz_to_quat(0.0, 0.0, yaw_in_rack)
            p = c
        elif orientation == "inverted":
            q = quat_mul(euler_xyz_to_quat(np.pi, 0.0, 0.0), euler_xyz_to_quat(0.0, 0.0, yaw_in_rack))
            p = c + np.array([0.0, 0.0, object_height])
        else:
            raise ValueError(orientation)
        poses[f"slot_{k}"] = T_wr @ pose_to_mat(p, q)
    return poses
