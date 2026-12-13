"""Five lightweight physical checkers for the checker-assisted robot agent.

Every checker shares one calibrated convention: it returns a score ``logit`` such that
``sigmoid(logit) = P(violated)`` — negative means satisfied, zero is on the boundary, and
``+4`` corresponds to 1 cm of geometric penetration (``scoring.GAIN = 400`` per meter).

The five checkers run in milliseconds without moving the robot:
  1. ``within``: analytic wire-height-aware rack cell containment (handles may overhang the open front).
  2. ``cfree``: analytic pairwise clearance against filled envelope SDFs (1.5 cm drift margin).
  3. ``hand_clearance``: analytic released open-hand proxy clearance vs. rack wires and live dishes.
  4. ``reach``: exact collision-aware release IK (or optional collision-aware reachability MLP via
     ``reach_mode="mlp"`` using ``checkpoints/reach_coll.pt``).
  5. ``orientation``: analytic sag-compensated tilt band + upward-approach guard + lightweight
     3-layer MLP post-release settle predictor (``checkpoints/rest.pt``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .. import policy
from ..geometry import hand_points_obj
from ..orientation import PLAN_BAND, approach_logit, band_logit
from ..scoring import GAIN, MARGIN, SceneScorer

OK_LOGIT, BAD_LOGIT, LIMIT_LOGIT = -5.0, 5.0, 2.0  # exact IK reach: ok / blocked / near joint limit
_REPO_ROOT = Path(__file__).resolve().parents[3]
REACH_CKPT = Path(os.environ.get("DISH_REACH_CKPT", str(_REPO_ROOT / "checkpoints/reach_coll.pt")))


def _f(x) -> float:
    return round(float(x), 3)


class Checkers:
    def __init__(self, env, place_z_for=None, reach_mode: str = "ik",
                 reach_ckpt: Optional[Path] = REACH_CKPT):
        self.env = env
        self.ids = list(env.object_ids)
        self.scorer = SceneScorer.build(env, self.ids, tilt=True, rest=True)
        self.place_z_for = place_z_for
        self.reach_mode = reach_mode
        self.reach_mlp = None
        if reach_mode == "mlp":
            from ..reach import ReachFactor
            self.reach_mlp = ReachFactor.load(str(reach_ckpt))
        self.T_wr = env.cfg.rack.T_world_rack()
        self.T_rw = np.linalg.inv(self.T_wr)
        self.S = float(self.scorer.S)

    # ------------------------------------------------------------------ tokens
    def _tok(self, m: int, spec: dict) -> torch.Tensor:
        tok = torch.zeros(4)
        tok[0] = float(spec["dx"]) / (self.S / 2.0)
        tok[1] = float(spec["dy"]) / (self.S / 2.0)
        g = self.scorer.geoms[m]
        if g.tilt is not None and spec.get("tilt") is not None:
            tok[2] = g.tilt.tok_of(float(spec["tilt"]))
        return tok

    def _evaluated(self, m: int, tok: torch.Tensor, cell: int) -> dict:
        xy, z, _, th = self.scorer.pose_of(tok.view(1, 4), m, torch.tensor([cell]))
        c = self.scorer.centers[cell]
        out = dict(cell=int(cell), dx=_f(xy[0, 0] - c[0]), dy=_f(xy[0, 1] - c[1]), z=_f(z[0]))
        if th is not None:
            out["tilt"] = _f(th[0])
        return out

    # ------------------------------------------------------------------ within / cfree
    @torch.no_grad()
    def within(self, oid: str, spec: dict) -> dict:
        m = self.ids.index(oid)
        tok = self._tok(m, spec).view(1, 4)
        cell = torch.tensor([int(spec["cell"])], dtype=torch.long)
        e = float(self.scorer.within_score(m, tok, cell)[0])
        return dict(logit=_f(e), factor="within (analytic wire-aware cell containment)",
                    evaluated_as=self._evaluated(m, tok[0], int(spec["cell"])))

    @torch.no_grad()
    def cfree(self, oa: str, spa: dict, ob: str, spb: dict) -> dict:
        a, b = self.ids.index(oa), self.ids.index(ob)
        if a == b:
            raise ValueError("cfree needs two different objects")
        tok_a = self._tok(a, spa).view(1, 4)
        tok_b = self._tok(b, spb).view(1, 4)
        ca = torch.tensor([int(spa["cell"])], dtype=torch.long)
        cb = torch.tensor([int(spb["cell"])], dtype=torch.long)
        e = float(self.scorer.cfree_score(a, tok_a, ca, b, tok_b, cb)[0])
        return dict(logit=_f(e), factor="cfree (analytic envelope SDF, 1.5 cm margin)",
                    same_cell=(int(spa["cell"]) == int(spb["cell"])),
                    evaluated_as={oa: self._evaluated(a, tok_a[0], int(spa["cell"])),
                                  ob: self._evaluated(b, tok_b[0], int(spb["cell"]))})

    # ------------------------------------------------------------------ hand / reach
    @torch.no_grad()
    def hand_clearance(self, oid: str, grasp, T_world_obj: np.ndarray, spec: dict) -> dict:
        """Released open hand proxy vs. cell tine rows / far rim bar and other dishes' envelope SDFs."""
        hp = hand_points_obj(grasp)
        T_ro = self.T_rw @ T_world_obj
        p_rack = torch.from_numpy(hp @ T_ro[:3, :3].T + T_ro[:3, 3]).float().unsqueeze(0)
        cell = int(spec["cell"])
        viol = float(self.scorer.box_violation(
            p_rack, torch.zeros(1, 2), self.scorer.cells[torch.tensor([cell])], open_front=True
        )[0])
        rack = GAIN * viol
        p_world = hp @ T_world_obj[:3, :3].T + T_world_obj[:3, 3]
        objs = {}
        for b, ob in enumerate(self.ids):
            if ob == oid:
                continue
            Tb = self.env.T_world_obj(ob)
            q = torch.from_numpy((p_world - Tb[:3, 3]) @ Tb[:3, :3]).float().unsqueeze(0)
            d = self.scorer.geoms[b].sdf.query(q)[0]
            objs[ob] = _f(GAIN * float((MARGIN - d).max()))
        worst = max([rack] + list(objs.values()))
        return dict(logit=_f(worst), rack=_f(rack), objects=objs,
                    factor="hand_clearance (analytic open-hand proxy vs. rack wires and other dishes' "
                           "envelopes, 1.5 cm margin)")

    def _release_T(self, oid: str, T_world_obj: np.ndarray) -> np.ndarray:
        T = np.array(T_world_obj, dtype=np.float64)
        if self.place_z_for is not None:
            T[2, 3] += float(self.place_z_for(self.env, oid))
        return T

    def reach(self, oid: str, grasp, T_world_obj: np.ndarray) -> dict:
        T_rel = self._release_T(oid, T_world_obj)
        if self.reach_mode == "mlp":
            with torch.no_grad():
                lg = float(self.reach_mlp.release_logits(
                    torch.from_numpy(T_rel).float().unsqueeze(0),
                    torch.from_numpy(np.asarray(grasp.T_obj_tcp)).float(),
                )[0])
            return dict(logit=_f(-lg), factor="reach (collision-aware reachability MLP on release hand pose)")
        from ...contracts import HOME_Q
        from ...planning import pick_place as pp
        from .. import planner_fixes as pf
        from .. import planner_tweaks as pt
        T_tcp = grasp.tcp_in_world(T_rel)
        pinch = pp.pinch_opening(self.env, grasp)
        pre = pp.pre_grasp_opening(grasp)
        fname = "reach (exact collision-aware IK of the release hand pose)"
        q, ok, _, _ = pf.ik_goal(self.env, T_tcp, HOME_Q, "release", pinch, oid, grasp.T_obj_tcp, seed=0, margin=0.0)
        if not ok or q is None:
            return dict(logit=BAD_LOGIT, ik="failed", factor=fname)
        if pf.config_blocked(self.env, q, pinch, oid, grasp.T_obj_tcp, margin=0.0, limit_margin=0.0):
            hits = pf.blocking_contacts(self.env, q, pinch, oid, grasp.T_obj_tcp, k=3)
            return dict(logit=BAD_LOGIT, ik=f"collision ({hits})", hits=hits, factor=fname)
        if pf.config_blocked(self.env, q, pinch, oid, grasp.T_obj_tcp, margin=0.0, limit_only=True):
            return dict(logit=LIMIT_LOGIT, ik="ok but within the joint-limit margin", factor=fname)
        state = self.env.get_state()
        try:
            self.env.set_arm_q(q)
            self.env.set_gripper(pre)
            self.env.set_object_T(oid, T_rel)
            clear = pt.hand_clearance(self.env, oid)
        finally:
            self.env.set_state(state)
        hc_min = pf.HAND_CLEAR_FIX if pt.FIXES else pt.HAND_CLEAR
        if clear < hc_min:
            return dict(logit=BAD_LOGIT,
                        ik=f"hand_body_too_close ({clear * 1000:.1f} mm < {hc_min * 1000:.0f} mm)",
                        hand_clearance_mm=round(clear * 1000, 2), factor=fname)
        return dict(logit=OK_LOGIT, ik="ok", hand_clearance_mm=round(clear * 1000, 2), factor=fname)

    # ------------------------------------------------------------------ orientation
    @torch.no_grad()
    def orientation(self, oid: str, spec: dict, T_world_obj: np.ndarray, grasp=None) -> dict:
        from ..grasps import MAX_UP
        m = self.ids.index(oid)
        g = self.scorer.geoms[m]
        kind = self.env.assets[oid].kind
        tilt = spec.get("tilt")
        if tilt is None:
            tilt = float(np.degrees(np.arccos(np.clip(T_world_obj[2, 2], -1, 1))))
        th = torch.tensor([float(tilt)])
        out = dict(tilt=_f(tilt), band_logit=_f(band_logit(th, kind)[0]),
                   band=list(policy.accept_band(kind)))
        if kind in PLAN_BAND:
            out["plan_band"] = list(PLAN_BAND[kind])
        if g.rest is not None:
            tok = self._tok(m, spec).view(1, 4)
            cell = torch.tensor([int(spec["cell"])], dtype=torch.long)
            xy = self.scorer.pose_of(tok, m, cell)[0]
            x_free = (xy[:, 0] - self.scorer.centers[int(spec["cell"])][0]).float() if g.rest.mode == "lean" \
                else torch.zeros(1)
            rl, pred, fall = g.rest.logits(th, x_free, torch.zeros(1), cell)
            out.update(rest_logit=_f(rl[0]), predicted_settled_tilt=_f(pred[0]),
                       p_falls=_f(torch.sigmoid(fall[0])),
                       rest_factor="learned post-release settle predictor (checkpoints/rest.pt): "
                                   "predicted resting tilt and P(falls / unstable / off rack)")
        else:
            out["rest_logit"] = None
            out["rest_factor"] = "none for this object (no leaning mode or no checkpoint)"
        if grasp is not None:
            T_tcp = self._release_T(oid, T_world_obj) @ np.asarray(grasp.T_obj_tcp)
            up = approach_logit(torch.tensor([float(T_tcp[2, 2])]), float(MAX_UP.get(kind, 0.2)))
            out["approach_up_logit"] = _f(up[0])
        return out
