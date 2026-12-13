"""Classical baseline: a top-down rim pinch computed from the point cloud alone.

The same observed cloud LNDF gets (``lndf.observed_cloud``), no learning and no shape
parameters from the catalog:

1. Rim ring: points within 5 mm of the highest point. Fit a circle to their xy (algebraic
   least squares, so a partial arc from one camera still gives the centre and radius).
2. Handle: points more than 1 cm outside that circle; azimuths within 45 deg of them are
   excluded.
3. For each candidate azimuth (every 30 deg, the side facing the robot base first), take a
   1 cm slab of points ``depth`` below the rim near that azimuth; the wall's mid-surface is
   the middle of their radial spread (or the rim radius minus 2.5 mm if only one face is seen).
4. Grasp: TCP on that mid-surface, closing axis radial, approach straight down. No tilt to
   the wall (the baseline has no notion of the wall's lean).
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..contracts import Grasp
from .lndf import observed_cloud


def _fit_circle(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([cx, cy]), float(np.sqrt(max(c + cx * cx + cy * cy, 1e-8)))


def heuristic_grasps(env, object_id: str, n: int = 6, exclude=None) -> List[Grasp]:
    pts = observed_cloud(env, object_id)
    z_top = float(np.percentile(pts[:, 2], 99.5))
    z_bot = float(pts[:, 2].min())
    ring = pts[pts[:, 2] > z_top - 0.005]
    center, R = _fit_circle(ring[:, :2])
    rel = pts[:, :2] - center
    rad = np.linalg.norm(rel, axis=1)
    az_pts = np.arctan2(rel[:, 1], rel[:, 0])
    handle_az = az_pts[rad > R + 0.010]
    height = z_top - z_bot
    depth = min(0.020, 0.4 * height)
    to_base = float(np.arctan2(-center[1], -center[0]))
    out = []
    for k in range(12):
        off = np.radians(30 * ((k + 1) // 2) * (1 if k % 2 else -1))
        az = to_base + off
        if len(handle_az) and np.min(np.abs((handle_az - az + np.pi) % (2 * np.pi) - np.pi)) < np.radians(45):
            continue
        slab = (np.abs(pts[:, 2] - (z_top - depth)) < 0.005) & \
               (np.abs((az_pts - az + np.pi) % (2 * np.pi) - np.pi) < np.radians(12))
        r_slab = rad[slab]
        if len(r_slab) >= 4 and r_slab.max() - r_slab.min() > 0.002:
            r_mid = 0.5 * (r_slab.max() + r_slab.min())
            wall = float(np.clip(r_slab.max() - r_slab.min(), 0.003, 0.008))
        else:
            r_mid = (float(np.median(r_slab)) if len(r_slab) else R) - 0.0025
            wall = 0.005
        radial = np.array([np.cos(az), np.sin(az), 0.0])
        T_world = np.eye(4)
        zax = np.array([0.0, 0.0, -1.0])
        x = np.cross(radial, zax)
        T_world[:3, :3] = np.stack([x, radial, zax], 1)
        T_world[:3, 3] = np.r_[center + r_mid * radial[:2], z_top - depth]
        T_obj_tcp = np.linalg.inv(env.T_world_obj(object_id)) @ T_world
        if exclude and any(np.linalg.norm(T_obj_tcp[:3, 3] - e[:3, 3]) < 0.012 for e in exclude):
            continue
        width = min(0.04, wall / 2 + max(min(0.016, 0.5 * (R - wall) - 0.003), 0.006))
        out.append(Grasp(object_id=object_id, T_obj_tcp=T_obj_tcp, width=width,
                         approach_dir_obj=T_obj_tcp[:3, 2].copy(), score=-float(abs(off)),
                         name=f"heur_az{np.degrees(off):+.0f}"))
        if len(out) >= n:
            break
    return out
