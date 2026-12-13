"""Analytic geometric scene scorer for the lightweight placement checkers.

Scores candidate dish placements in the wire dishwasher rack in milliseconds without
moving the robot:

* **Cell containment** (``within``): checks each dish's observed surface points against
  the rack cell wire bounds only below the actual wire heights (rim bar and tine tips),
  allowing mug handles to overhang the open front toward the robot.
* **Pairwise clearance** (``cfree``): queries each dish's surface points against the other
  dish's filled envelope SDF (``geometry.envelope_sdf``) with a 1.5 cm safety margin for
  post-release settling drift.

All scores follow one calibrated convention: ``sigmoid(score) = P(violated)`` — negative
means satisfied, zero is on the boundary, and ``+4`` corresponds to 1 cm of penetration
(``GAIN = 400`` per meter).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from . import policy
from .geometry import SdfGrid, envelope_sdf, subsample
from .orientation import REST_CKPT, RestTerm, TiltSpec, load_rest

GAIN = 400.0           # score units per meter of violation
MARGIN = 0.015         # required pairwise clearance between dishes (m)
WITHIN_MARGIN = 0.008  # required clearance to rack tine rows / side walls (m)
N_CLOUD = 256

_SDF_CACHE: Dict[str, SdfGrid] = {}


@dataclass
class ObjectGeom:
    object_id: str
    pts: torch.Tensor                         # (N, 3) policy-posed cloud, rack frame, before xy translation
    R: torch.Tensor                           # (3, 3) policy rotation (object -> rack)
    z: float                                  # policy height of object origin in rack frame
    y_pinned: Optional[float]                 # leaning objects: y offset from cell center (row-pinned)
    sdf: SdfGrid                              # envelope SDF in object frame
    handle_mask: Optional[torch.Tensor] = None
    x_pinned: Optional[float] = None          # lean_y objects: x offset from cell center (far-bar-pinned)
    pts_obj: Optional[torch.Tensor] = None    # (N, 3) surface cloud in object frame
    tilt: Optional[TiltSpec] = None
    kind: str = ""
    nominal_tilt: Optional[float] = None
    rest: Optional[RestTerm] = None


class SceneScorer:
    """Bound to one dishwasher scene: rack cell geometry, per-dish clouds/SDFs, and settle predictor."""

    def __init__(self, object_ids: List[str], geoms: List[ObjectGeom], cells: np.ndarray,
                 centers: np.ndarray, S: float, z_tine: float, z_rim: float, device: str = "cpu"):
        self.object_ids = list(object_ids)
        self.geoms = geoms
        self.cells_np = np.asarray(cells, dtype=np.float64)
        self.centers_np = np.asarray(centers, dtype=np.float64)
        self.cells = torch.as_tensor(cells, dtype=torch.float32, device=device)      # (K, 4) xmin xmax ymin ymax
        self.centers = torch.as_tensor(centers, dtype=torch.float32, device=device)  # (K, 2)
        self.S = float(S)
        self.z_tine = float(z_tine)
        self.z_rim = float(z_rim)
        self.device = device
        self.R = torch.stack([g.R for g in geoms]).to(device).float()
        self.z = torch.tensor([g.z for g in geoms], dtype=torch.float32, device=device)
        self.ypin = torch.tensor([float("nan") if g.y_pinned is None else g.y_pinned for g in geoms],
                                 dtype=torch.float32, device=device)
        self.xpin = torch.tensor([float("nan") if g.x_pinned is None else g.x_pinned for g in geoms],
                                 dtype=torch.float32, device=device)
        self.body_pts, self.full_pts = [], []
        self.body_obj, self.full_obj = [], []
        for g in geoms:
            p = g.pts.to(device).float()
            body = p if g.handle_mask is None else p[~g.handle_mask.to(device)]
            self.body_pts.append(body)
            self.full_pts.append(p)
            if g.tilt is not None:
                po = g.pts_obj.to(device).float()
                bo = po if g.handle_mask is None else po[~g.handle_mask.to(device)]
                self.body_obj.append(bo)
                self.full_obj.append(po)
            else:
                self.body_obj.append(None)
                self.full_obj.append(None)

    @classmethod
    def build(cls, env, object_ids: List[str], side: int = +1, device: str = "cpu",
              tilt: bool = True, rest: bool = True, rest_ckpt: Optional[Path] = REST_CKPT) -> "SceneScorer":
        cfg = env.cfg.rack
        T_wr = cfg.T_world_rack()
        T_rw = np.linalg.inv(T_wr)
        K = cfg.n_slots
        cells = np.array([policy.cell_bounds(cfg, k) for k in range(K)])
        centers = np.stack([(cells[:, 0] + cells[:, 1]) / 2, (cells[:, 2] + cells[:, 3]) / 2], 1)
        S = float(cfg.slot_width)

        rest_model = load_rest(rest_ckpt, device) if rest else None
        geoms = []
        for oid in object_ids:
            asset = env.assets[oid]
            T_ro = T_rw @ policy.rack_pose(env, oid, cell=0, x=0.0, side=side)
            R, t = T_ro[:3, :3], T_ro[:3, 3]
            mode = policy.target_mode(asset, side)
            y_rel = None if mode.name != "lean" else float(t[1] - centers[0, 1])
            x_rel = None if mode.name != "lean_y" else float(t[0] - centers[0, 0])
            if mode.name == "lean_y":
                y_rel = float(t[1] - centers[0, 1])
            pts = subsample(np.asarray(asset.surface_points, np.float64), N_CLOUD)
            handle = None
            di = asset.meta.get("decomposer_info") or {}
            if di.get("handle_dir_deg") is not None and di.get("R_body") is not None:
                az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
                daz = np.abs((az - float(di["handle_dir_deg"]) + 180.0) % 360.0 - 180.0)
                rb = np.asarray(di["R_body"], float)
                r_at = np.interp(pts[:, 2], np.linspace(0, asset.height, len(rb)), rb)
                handle = torch.from_numpy((daz < 40.0) & (np.linalg.norm(pts[:, :2], axis=1) > r_at + 0.006))
            posed = pts @ R.T + np.array([0.0, 0.0, t[2]])
            if asset.name not in _SDF_CACHE:
                _SDF_CACHE[asset.name] = envelope_sdf(asset)
            tspec = TiltSpec.build(env, oid, centers[0], side=side, device=device) if (tilt and mode.leaning) else None
            rterm = None
            if rest_model is not None and mode.leaning:
                r_, H_ = policy.rim_geometry(asset)
                rterm = RestTerm(rest_model, asset.kind, mode.name, r_, H_, K)
            geoms.append(ObjectGeom(
                object_id=oid,
                pts=torch.from_numpy(posed),
                R=torch.from_numpy(R.copy()),
                z=float(t[2]),
                y_pinned=y_rel,
                sdf=_SDF_CACHE[asset.name],
                handle_mask=handle,
                x_pinned=x_rel,
                pts_obj=torch.from_numpy(pts.copy()),
                tilt=tspec,
                kind=asset.kind,
                nominal_tilt=float(mode.tilt_deg) if mode.leaning else None,
                rest=rterm,
            ))
        return cls(
            object_ids=object_ids,
            geoms=geoms,
            cells=cells,
            centers=centers,
            S=S,
            z_tine=cfg.base_height + cfg.tine_height + 0.01,
            z_rim=cfg.base_height + cfg.rim_height + 0.01,
            device=device,
        )

    # ------------------------------------------------------------------ pose decoding
    def xy_of(self, tok: torch.Tensor, m: int, cell: torch.Tensor) -> torch.Tensor:
        if self.geoms[m].tilt is not None:
            return self.pose_of(tok, m, cell)[0]
        xy = self.centers[cell] + tok[:, :2] * (self.S / 2.0)
        if not torch.isnan(self.ypin[m]):
            xy = torch.stack([xy[:, 0], self.centers[cell][:, 1] + self.ypin[m]], dim=-1)
        if not torch.isnan(self.xpin[m]):
            xy = torch.stack([self.centers[cell][:, 0] + self.xpin[m], xy[:, 1]], dim=-1)
        return xy

    def pose_of(self, tok: torch.Tensor, m: int, cell: torch.Tensor):
        B = tok.shape[0]
        g = self.geoms[m]
        if g.tilt is None:
            return self.xy_of(tok, m, cell), self.z[m].expand(B), self.R[m].expand(B, 3, 3), None
        th = g.tilt.tilt_of(tok[:, 2])
        off = g.tilt.offsets(th)
        c = self.centers[cell]
        if g.tilt.mode == "lean":
            xy = torch.stack([c[:, 0] + tok[:, 0] * (self.S / 2.0), c[:, 1] + off[:, 1]], dim=-1)
        else:
            xy = c + off[:, :2]
        return xy, off[:, 2], g.tilt.rot(th), th

    def _posed(self, m: int, which: str, R: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.geoms[m].tilt is None:
            return (self.body_pts if which == "body" else self.full_pts)[m]
        P = (self.body_obj if which == "body" else self.full_obj)[m]
        lift = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1).unsqueeze(1)
        return torch.matmul(P.unsqueeze(0), R.transpose(1, 2)) + lift

    # ------------------------------------------------------------------ cell containment
    def box_violation(self, p: torch.Tensor, xy: torch.Tensor, cell: torch.Tensor, open_front: bool,
                      check_y: bool = True, check_x_far: bool = True) -> torch.Tensor:
        """Worst penetration (m, > 0 outside) of rack-frame points ``p`` into wire walls of ``cell``."""
        p = p if p.dim() == 3 else p.unsqueeze(0)
        px = p[..., 0] + xy[:, 0:1]
        low_rim = (p[..., 2] <= self.z_rim).to(px.dtype)
        low_tine = (p[..., 2] <= self.z_tine).to(px.dtype)
        far = torch.full_like(px, -1.0)
        vx_far = torch.where(low_rim > 0, px - cell[:, 1:2] + WITHIN_MARGIN, far)
        if not check_x_far:
            vx_far = far
        if open_front:
            vx = vx_far
        else:
            vx_near = torch.where(low_rim > 0, cell[:, 0:1] + WITHIN_MARGIN - px, far)
            vx = torch.maximum(vx_near, vx_far)
        if not check_y:
            return vx.max(dim=1).values
        py = p[..., 1] + xy[:, 1:2]
        vy = torch.maximum(cell[:, 2:3] + WITHIN_MARGIN - py, py - cell[:, 3:4] + WITHIN_MARGIN)
        inside_x = (px >= cell[:, 0:1] - WITHIN_MARGIN).to(px.dtype)
        vy = torch.where((low_tine * inside_x) > 0, vy, far)
        return torch.maximum(vx, vy).max(dim=1).values

    def within_score(self, m: int, tok: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """(B,) containment score for object ``m`` in ``cell`` (negative = inside)."""
        xy, z, R, _ = self.pose_of(tok, m, cell)
        cb = self.cells[cell]
        viol = self.box_violation(
            self._posed(m, "body", R, z), xy, cb, open_front=False,
            check_y=bool(torch.isnan(self.ypin[m])),
            check_x_far=bool(torch.isnan(self.xpin[m])),
        )
        g = self.geoms[m]
        if g.handle_mask is not None and bool(g.handle_mask.any()):
            hp = g.pts.to(tok.device).float()[g.handle_mask.to(tok.device)]
            viol = torch.maximum(viol, self.box_violation(hp, xy, cb, open_front=True))
        return GAIN * viol

    # ------------------------------------------------------------------ pairwise clearance
    def _penetration_ab(self, a: int, pose_a, b: int, pose_b) -> torch.Tensor:
        """Worst penetration depth (m) of object ``a`` surface points into object ``b`` envelope SDF."""
        xa, za, Ra, _ = pose_a
        xb, zb, Rb, _ = pose_b
        B = xa.shape[0]
        pa = self._posed(a, "full", Ra, za)
        pa = pa if pa.dim() == 3 else pa.unsqueeze(0)
        world = pa + torch.cat([xa, torch.zeros(B, 1, device=xa.device)], -1).unsqueeze(1)
        tb = torch.cat([xb, zb.reshape(B, 1)], -1)
        q_in_b = torch.matmul(world - tb.unsqueeze(1), Rb)
        d = self.geoms[b].sdf.query(q_in_b)
        return (MARGIN - d).max(dim=-1).values

    def cfree_score(self, a: int, tok_a: torch.Tensor, cell_a: torch.Tensor,
                    b: int, tok_b: torch.Tensor, cell_b: torch.Tensor) -> torch.Tensor:
        """(B,) symmetric pairwise envelope-SDF clearance score (negative = clear by >= 1.5 cm)."""
        pa = self.pose_of(tok_a, a, cell_a)
        pb = self.pose_of(tok_b, b, cell_b)
        pen = torch.maximum(self._penetration_ab(a, pa, b, pb), self._penetration_ab(b, pb, a, pa))
        return GAIN * pen
