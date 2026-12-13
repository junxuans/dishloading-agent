"""Point-cloud geometry utilities for placement and hand-clearance checking.

Computes a solid *envelope* signed-distance field (SDF) for each dish directly from its
observed surface point cloud (body of revolution out to the outer wall plus dilated thin
features such as mug handles), so inverted containers properly block their enclosed
interior cavity. Also provides a conservative point proxy of the open Franka FR3 hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from ..contracts import quat_to_mat


@dataclass
class SdfGrid:
    """Signed distance (m, negative inside) on a regular grid in the OBJECT frame."""
    lo: np.ndarray            # (3,) grid origin
    hi: np.ndarray            # (3,)
    sdf: torch.Tensor         # (1, 1, D, H, W) float32, indexed [z, y, x]

    @classmethod
    def from_mask(cls, inside: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> "SdfGrid":
        res = np.asarray(inside.shape)
        spacing = (hi - lo) / (res - 1)
        d_out = ndimage.distance_transform_edt(~inside, sampling=spacing)
        d_in = ndimage.distance_transform_edt(inside, sampling=spacing)
        sdf = (d_out - d_in).astype(np.float32)                          # (nx, ny, nz)
        t = torch.from_numpy(np.ascontiguousarray(sdf.transpose(2, 1, 0)))[None, None]   # [z, y, x]
        return cls(lo=lo.astype(np.float64), hi=hi.astype(np.float64), sdf=t)

    def query(self, pts: torch.Tensor) -> torch.Tensor:
        """``pts`` (B, N, 3) in the object frame -> signed distance (B, N). Outside the grid the
        value is extrapolated by clamping (always outside the object there)."""
        lo = torch.as_tensor(self.lo, dtype=pts.dtype, device=pts.device)
        hi = torch.as_tensor(self.hi, dtype=pts.dtype, device=pts.device)
        u = 2.0 * (pts - lo) / (hi - lo) - 1.0                          # [-1, 1]
        far = (u.abs() > 1.0).any(dim=-1)                                # (B, N)
        u = u.clamp(-1.0, 1.0)
        B, N, _ = pts.shape
        g = u.view(B, 1, 1, N, 3)                                        # grid_sample wants (x, y, z)
        out = F.grid_sample(self.sdf.to(pts.device).expand(B, -1, -1, -1, -1), g,
                            mode="bilinear", padding_mode="border", align_corners=True)
        d = out.view(B, N)
        # beyond the grid: add the clamped-away distance so far points read as far
        extra = ((pts - lo).clamp(max=0.0).abs() + (pts - hi).clamp(min=0.0)).norm(dim=-1)
        return d + extra * far.to(d.dtype)


def envelope_mask(points: np.ndarray, res: int = 48, pad: float = 0.03, wall: float = 0.012,
                  handle_dir_deg: Optional[float] = None, body_radius: Optional[np.ndarray] = None,
                  height: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel mask of the solid envelope of a container from its surface samples.

    inside := within ``wall`` of any surface sample (the shell and thin parts such as handles)
              OR inside the body of revolution bounded by the outer wall radius at that height.
    """
    lo = points.min(0) - pad
    hi = points.max(0) + pad
    axes = [np.linspace(lo[a], hi[a], res) for a in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid = np.stack([gx, gy, gz], -1).reshape(-1, 3)

    # shell: distance to the nearest sample
    from scipy.spatial import cKDTree
    d, _ = cKDTree(points).query(grid, k=1)
    inside = d <= wall

    # body of revolution: outer radius per height band from the body samples (handle excluded)
    z = points[:, 2]
    r = np.linalg.norm(points[:, :2], axis=1)
    body = np.ones(len(points), bool)
    if handle_dir_deg is not None and body_radius is not None:
        az = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
        daz = np.abs((az - handle_dir_deg + 180.0) % 360.0 - 180.0)
        rb = np.interp(z, np.linspace(z.min(), z.max(), len(body_radius)), body_radius)
        body = ~((daz < 40.0) & (r > rb + 0.5 * wall))      # handle: on the handle side, beyond the wall
    nb = 24
    zb = np.linspace(z.min(), z.max(), nb + 1)
    r_out = np.zeros(nb)
    for k in range(nb):
        sel = body & (z >= zb[k]) & (z <= zb[k + 1])
        r_out[k] = np.percentile(r[sel], 98) if sel.any() else 0.0
    r_out = np.maximum.accumulate(r_out[::-1])[::-1] if False else r_out   # keep the measured profile
    gz_flat = grid[:, 2]
    band = np.clip(((gz_flat - z.min()) / max(z.max() - z.min(), 1e-6) * nb).astype(int), 0, nb - 1)
    in_body = (np.linalg.norm(grid[:, :2], axis=1) <= r_out[band]) & (gz_flat >= z.min()) & (gz_flat <= z.max())
    inside |= in_body
    return inside.reshape(res, res, res), lo, hi


def envelope_sdf(asset, res: int = 48) -> SdfGrid:
    """Envelope SDF grid of an asset in its object frame (origin at the bottom centre)."""
    pts = np.asarray(asset.surface_points, dtype=np.float64)
    di = asset.meta.get("decomposer_info") or {}
    hd = di.get("handle_dir_deg")
    rb = di.get("R_body")
    mask, lo, hi = envelope_mask(pts, res=res, handle_dir_deg=None if hd is None else float(hd),
                                 body_radius=None if rb is None else np.asarray(rb, float),
                                 height=float(asset.height))
    return SdfGrid.from_mask(mask, lo, hi)


# --------------------------------------------------------------------------------------- #
# hand cloud in the TCP frame (z = approach toward the object, y = closing axis)
# --------------------------------------------------------------------------------------- #
def hand_points_tcp(width: float = 0.04, n: int = 240, seed: int = 0) -> np.ndarray:
    """Surface samples of a Franka-hand-sized proxy: two fingers at opening ``width`` (per finger),
    the hand body behind them and the wrist flange. Rough, deliberately a little fat (clearance)."""
    rng = np.random.default_rng(seed)

    def box(c, h, k):
        p = rng.uniform(-1, 1, (k, 3)) * h
        face = rng.integers(0, 3, k); sign = rng.choice([-1.0, 1.0], k)
        p[np.arange(k), face] = sign * np.asarray(h)[face]
        return p + c

    parts = [box((0.0, 0.0, -0.11), (0.03, 0.105, 0.05), n // 2),          # hand body, 6 x 21 x 10 cm
             box((0.0, +(width + 0.009), -0.03), (0.011, 0.009, 0.03), n // 8),   # fingers
             box((0.0, -(width + 0.009), -0.03), (0.011, 0.009, 0.03), n // 8),
             box((0.0, 0.0, -0.19), (0.045, 0.045, 0.03), n // 4)]          # wrist flange
    return np.concatenate(parts).astype(np.float64)


def hand_points_obj(grasp, width: Optional[float] = None) -> np.ndarray:
    """Hand proxy points in the OBJECT frame for ``grasp`` (T_obj_tcp)."""
    w = 0.02 if width is None else float(width)
    p = hand_points_tcp(width=w)
    T = np.asarray(grasp.T_obj_tcp, dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]


def posed_points(points_obj: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate object-frame points into the policy orientation (translation applied later)."""
    return points_obj @ np.asarray(R, dtype=np.float64).T


def subsample(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(points) <= n:
        return points
    idx = np.random.default_rng(seed).choice(len(points), n, replace=False)
    return points[idx]
