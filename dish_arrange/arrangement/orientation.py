"""Orientation geometry and settle-risk scoring for leaning tableware.

Computes contact-consistent rack poses (rotation ``R(tilt)`` and contact offsets ``z(tilt)``,
pinned row ``y`` for plates, far-bar ``x`` for bowls) as a function of planned tilt angle,
plus three orientation scores combined via smooth probabilistic OR (``sp_or``):

* ``band_logit``: soft hinge on signed distance to the kind's planning or acceptance tilt band.
* ``approach_logit``: penalizes released-hand approach axes pointing upward beyond ``grasps.MAX_UP``.
* ``RestTerm``: wraps the lightweight 3-layer MLP settle predictor (``rest_model.py``) trained on
  MuJoCo settle rollouts to predict final resting tilt and fall/instability risk after release.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import policy

# token range per (kind, mode), degrees: tok -1 -> lo, +1 -> hi
TILT_RANGE = {("bowl", "lean_y"): (117.0, 124.0), ("bowl", "lean"): (95.0, 135.0), ("plate", "lean"): (78.0, 96.0)}
PLAN_BAND = {"bowl": (117.5, 123.5), "plate": (80.0, 94.0)}
TILT_CLAMP = (20.0, 175.0)          # physical clamp of the decoded tilt (geometry tables cover this range)
TABLE_STEP = 0.5                    # degrees between precomputed offset-table entries
BAND_SLOPE = 5.0 / 15.0             # logits per degree outside the acceptance band (15 deg out -> +5)
BAND_SOFT = 2.0                     # degrees: smoothing of the hinge (log-sum-exp temperature)
UP_GAIN = 20.0                      # logits per unit of upward approach beyond grasps.MAX_UP
OFF_LOGIT = -30.0                   # "no violation"
REST_CKPT = Path(__file__).resolve().parents[2] / "checkpoints/rest.pt"


def sp_or(a: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Logit e with softplus(e) = softplus(a) + softplus(d) (independent-violation union); ``a`` unchanged where
    ``d`` is off (<= OFF_LOGIT + 1)."""
    on = d > OFF_LOGIT + 1.0
    s = F.softplus(a) + F.softplus(torch.where(on, d, torch.full_like(d, -80.0)))
    big = s > 20.0
    # both torch.where branches are differentiated: keep the unselected one finite (no inf/NaN gradients)
    small = torch.log(torch.expm1(torch.where(big, torch.ones_like(s), s).clamp(min=1e-30)))
    e = torch.where(big, s, small)
    return torch.where(on, e, a)


def tilt_range(kind: str, mode: str) -> Tuple[float, float]:
    if (kind, mode) in TILT_RANGE:
        return TILT_RANGE[(kind, mode)]
    _, lo, hi = policy.accept_band(kind)
    return float(lo), float(hi)


def band_logit(tilt: torch.Tensor, kind: str, use_plan_band: bool = True) -> torch.Tensor:
    """Soft hinge on the signed distance (deg, negative inside) of ``tilt`` to the planning band
    (``PLAN_BAND`` when ``use_plan_band=True``) or the acceptance band (``policy.ACCEPT``)."""
    if use_plan_band and kind in PLAN_BAND:
        lo, hi = PLAN_BAND[kind]
    else:
        _, lo, hi = policy.accept_band(kind)
    a = torch.stack([(lo - tilt) / BAND_SOFT, (tilt - hi) / BAND_SOFT], 0)
    d = BAND_SOFT * torch.logsumexp(a, 0)
    return BAND_SLOPE * d


def approach_logit(az: torch.Tensor, max_up: float) -> torch.Tensor:
    """``az``: world z component of the released hand's approach axis (TCP z) -> logit (> 0: points up)."""
    return UP_GAIN * (az - float(max_up))


# ----------------------------------------------------------------------------- rotations
def rot_x(th: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(th), torch.sin(th)
    o, z = torch.ones_like(th), torch.zeros_like(th)
    return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2)


def rot_y(th: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(th), torch.sin(th)
    o, z = torch.ones_like(th), torch.zeros_like(th)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)


def rot_z(th: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(th), torch.sin(th)
    o, z = torch.ones_like(th), torch.zeros_like(th)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def posed_rack(cfg, asset, mode: str, tilt_deg: float, cell: int, x: float = 0.0, y: Optional[float] = None,
               side: int = +1) -> np.ndarray:
    """Rack-frame 4x4 of ``asset`` in ``cell`` with an explicit mode / tilt (``policy.rack_pose`` with the mode
    chosen by the caller). ``lean``: ``x`` free, y pinned by the row (``y`` = extra gap AWAY from the row);
    ``lean_y``: x pinned by the far bar, ``y`` offset from the cell centre (default 0)."""
    r, H = policy.rim_geometry(asset)
    if mode == "lean":
        T = policy.lean_pose_rack(cfg, cell, r, H, tilt_deg, side=side, x=x)
        if y:
            T[1, 3] -= side * float(y)
        return T
    if mode == "lean_y":
        from ..rack import slot_centers_rack
        yc = slot_centers_rack(cfg)[cell][1] + (0.0 if y is None else float(y))
        return policy.lean_y_pose_rack(cfg, cell, r, H, tilt_deg, y=yc, yaw_deg=policy.flat_yaw_deg(asset))
    raise ValueError(f"no tilt for mode {mode!r}")


@dataclass
class TiltSpec:
    """Tilt variable of one leaning object: token map, R(tilt), contact offsets(tilt)."""
    kind: str
    mode: str                    # "lean" | "lean_y"
    lo: float
    hi: float
    side: int
    yaw: float                   # lean_y: flat yaw (rad) applied about the object axis first
    grid: torch.Tensor           # (n,) degrees
    off: torch.Tensor            # (n, 3): x offset from the cell centre (lean_y; 0 for lean), y offset, z
    nominal: float               # the policy tilt (MODES) of this kind

    @classmethod
    def build(cls, env, object_id: str, centers0: np.ndarray, side: int = +1, device: str = "cpu") -> "TiltSpec":
        cfg = env.cfg.rack
        asset = env.assets[object_id]
        mode = policy.target_mode(asset, side)
        lo, hi = tilt_range(asset.kind, mode.name)
        grid = np.arange(TILT_CLAMP[0], TILT_CLAMP[1] + 1e-9, TABLE_STEP)
        off = np.zeros((len(grid), 3))
        for k, t in enumerate(grid):
            T = posed_rack(cfg, asset, mode.name, float(t), 0, side=side)
            off[k] = [T[0, 3] - centers0[0] if mode.name == "lean_y" else 0.0, T[1, 3] - centers0[1], T[2, 3]]
        spec = cls(asset.kind, mode.name, float(lo), float(hi), int(side),
                   np.radians(policy.flat_yaw_deg(asset)) if mode.name == "lean_y" else 0.0,
                   torch.as_tensor(grid, dtype=torch.float32, device=device),
                   torch.as_tensor(off, dtype=torch.float32, device=device), float(mode.tilt_deg))
        # the closed-form rotation must be the policy's
        for t in (lo, mode.tilt_deg, hi):
            R_pol = posed_rack(cfg, asset, mode.name, float(t), 0, side=side)[:3, :3]
            R_t = spec.rot(torch.tensor([float(t)], device=device))[0].cpu().double().numpy()
            assert np.abs(R_pol - R_t).max() < 1e-5, (object_id, t, R_pol, R_t)
        return spec

    # token <-> tilt
    def tilt_of(self, tok_z: torch.Tensor) -> torch.Tensor:
        mid, half = (self.lo + self.hi) / 2.0, (self.hi - self.lo) / 2.0
        return (mid + half * tok_z).clamp(TILT_CLAMP[0], TILT_CLAMP[1])

    def tok_of(self, tilt_deg: float) -> float:
        mid, half = (self.lo + self.hi) / 2.0, (self.hi - self.lo) / 2.0
        return float((tilt_deg - mid) / half)

    def rot(self, tilt_deg: torch.Tensor) -> torch.Tensor:
        th = torch.deg2rad(tilt_deg)
        if self.mode == "lean":
            return rot_x(self.side * th)
        return rot_y(-th) @ rot_z(torch.full_like(th, self.yaw))

    def offsets(self, tilt_deg: torch.Tensor) -> torch.Tensor:
        """(B,) degrees -> (B, 3) contact offsets, linear interpolation in the table (differentiable)."""
        u = (tilt_deg - float(self.grid[0])) / TABLE_STEP
        i0 = u.detach().floor().long().clamp(0, self.grid.numel() - 2)
        w = (u - i0.to(u.dtype)).unsqueeze(-1)
        return self.off[i0] * (1.0 - w) + self.off[i0 + 1] * w


# ----------------------------------------------------------------------------- rest factor
class RestTerm:
    """Learned settle predictor bound to one object: static features (geometry, mode) + the cell / pose ones."""

    def __init__(self, model, kind: str, mode: str, r: float, H: float, n_cells: int):
        self.model, self.kind, self.mode, self.r, self.H, self.n_cells = model, kind, mode, r, H, n_cells

    def logits(self, tilt: torch.Tensor, x_free: torch.Tensor, y_free: torch.Tensor, cell: torch.Tensor):
        """(B,) planned tilt / free offsets / cell -> (rest logit (B,), predicted settled tilt (B,), fall logit)."""
        from .rest_model import features
        f = features(self.r, self.H, self.mode, tilt, x_free, y_free, cell, self.n_cells)
        pred, fall = self.model(f)
        return sp_or(band_logit(pred, self.kind, use_plan_band=False), fall), pred, fall


def load_rest(path: Optional[Path] = REST_CKPT, device: str = "cpu"):
    """The trained rest model, or None (no checkpoint -> analytic facing only)."""
    if path is None or not Path(path).exists():
        return None
    try:
        from .rest_model import RestNet
        return RestNet.load(str(path), device=device)
    except Exception as e:                      # a stale / incompatible checkpoint must not break the search
        print(f"[orientation] rest model {path} not loaded ({e}); analytic facing only")
        return None
