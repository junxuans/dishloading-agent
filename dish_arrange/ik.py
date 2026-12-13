"""Damped-least-squares inverse kinematics for the FR3 arm (7 DoF).

Used by tests/demos and as a fallback for the motion-planning module. Solves for
arm joint angles that put a site (default "tcp") at a target pose. Works on a
scratch copy of MjData so the environment state is untouched.
"""
from __future__ import annotations

from typing import Optional, Tuple

import mujoco
import numpy as np

from .contracts import ARM_JOINTS, HOME_Q, TCP_SITE, quat_to_mat


def _arm_indices(model: mujoco.MjModel) -> Tuple[np.ndarray, np.ndarray]:
    qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
    dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
    return qadr, dadr


def _orientation_error(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    """Rotation vector that takes R_cur to R_tgt (world frame)."""
    R = R_tgt @ R_cur.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def solve_ik(model: mujoco.MjModel, data: mujoco.MjData, target_pos, target_quat=None,
             target_mat=None, q0: Optional[np.ndarray] = None, site: str = TCP_SITE,
             max_iters: int = 200, pos_tol: float = 5e-4, rot_tol: float = 2e-3,
             damping: float = 1e-3, step_scale: float = 0.8, posture_weight: float = 0.02,
             posture_q: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None,
             n_restarts: int = 5):
    """Return (q, success, pos_err, rot_err). Orientation is optional (position-only IK)."""
    qadr, dadr = _arm_indices(model)
    lo, hi = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS]].T
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    sid = model.site(site).id
    R_tgt = None
    if target_mat is not None:
        R_tgt = np.asarray(target_mat, dtype=np.float64)
    elif target_quat is not None:
        R_tgt = quat_to_mat(target_quat)
    target_pos = np.asarray(target_pos, dtype=np.float64)
    posture_q = HOME_Q if posture_q is None else np.asarray(posture_q)
    rng = rng or np.random.default_rng(0)

    best = (None, False, np.inf, np.inf)
    for restart in range(n_restarts):
        if restart == 0:
            q = (data.qpos[qadr] if q0 is None else np.asarray(q0)).copy()
        else:
            q = rng.uniform(lo, hi) * 0.5 + HOME_Q * 0.5
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        for it in range(max_iters + 1):
            scratch.qpos[qadr] = q
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            p = scratch.site_xpos[sid]
            R = scratch.site_xmat[sid].reshape(3, 3)
            e_p = target_pos - p
            e_r = _orientation_error(R, R_tgt) if R_tgt is not None else np.zeros(0)
            pos_err, rot_err = np.linalg.norm(e_p), (np.linalg.norm(e_r) if R_tgt is not None else 0.0)
            if pos_err < pos_tol and rot_err < rot_tol:
                return q, True, pos_err, rot_err
            if it == max_iters:
                break
            mujoco.mj_jacSite(model, scratch, jacp, jacr, sid)
            J = jacp[:, dadr] if R_tgt is None else np.vstack([jacp[:, dadr], jacr[:, dadr]])
            e = e_p if R_tgt is None else np.concatenate([e_p, e_r])
            JJt = J @ J.T + damping * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(JJt, e)
            # Nullspace posture bias toward posture_q.
            N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            dq += posture_weight * (N @ (posture_q - q))
            q = np.clip(q + step_scale * dq, lo, hi)
        if pos_err < best[2]:
            best = (q.copy(), False, pos_err, rot_err)
    return best
