"""Diffusion motion planner for the Franka, in the sense of Diffuser and MPD.

The network is the 1D temporal U-Net from the ``diffusers`` library (the same
backbone as Janner's Diffuser and Carvalho's Motion Planning Diffusion). It
denoises a fixed-length joint trajectory conditioned on the start and goal
joints. A sample is kept only when ``env.forbidden_contacts`` is clear,
including a carried mug.

This U-Net does not take the scene as input, so it is not the planner for a new
layout. Scene-conditioned diffusion is ``planner="edmp"``: the published EDMP
prior, with a cost built from the geoms currently in the model. Training this
local net is optional and only reproduces paths it has been shown. Train with
``scripts/train_diffusion_planner.py``. Planning restores the caller's state.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..contracts import MotionResult
from .rrt import DIST_TOL, densify_path, shortcut_path

HORIZON = 32
N_DIFFUSION = 64
DDIM_STEPS = 16
CHECKPOINT = Path(__file__).resolve().parents[2] / "outputs" / "diffusion" / "unet.pt"


def build_unet():
    from diffusers import UNet1DModel

    return UNet1DModel(
        sample_size=HORIZON,
        in_channels=21,
        out_channels=7,
        layers_per_block=1,
        block_out_channels=(32, 64),
        norm_num_groups=8,
        down_block_types=("DownBlock1D", "DownBlock1D"),
        up_block_types=("UpBlock1D", "UpBlock1D"),
    )


def make_scheduler(kind="ddpm"):
    if kind == "ddim":
        from diffusers import DDIMScheduler
        cls = DDIMScheduler
    else:
        from diffusers import DDPMScheduler
        cls = DDPMScheduler
    return cls(
        num_train_timesteps=N_DIFFUSION,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        clip_sample_range=1.0,
        prediction_type="sample",
    )


def fit_horizon(path, horizon=HORIZON):
    """Resample a (T, 7) joint path to ``horizon`` rows."""
    path = np.asarray(path, dtype=np.float32)
    if len(path) == 1:
        return np.repeat(path, horizon, axis=0)
    index = np.linspace(0, len(path) - 1, horizon)
    left = np.floor(index).astype(int)
    right = np.minimum(left + 1, len(path) - 1)
    weight = (index - left).astype(np.float32)[:, None]
    return path[left] * (1.0 - weight) + path[right] * weight


def normalize_q(q, lo, hi):
    span = np.maximum(hi - lo, 1e-6)
    return (2.0 * (np.asarray(q, dtype=np.float32) - lo) / span - 1.0).astype(np.float32)


def denormalize_q(q, lo, hi):
    return ((np.asarray(q, dtype=np.float32) + 1.0) * 0.5 * (hi - lo) + lo).astype(np.float32)


def sample_trajectories(model, scheduler, start, goal, n, steps=DDIM_STEPS):
    """Draw ``n`` normalized trajectories, shape (n, horizon, 7). Endpoints match the request."""
    import torch

    model.eval()
    start = start.expand(n, -1)
    goal = goal.expand(n, -1)
    condition = torch.cat([
        start[:, :, None].expand(-1, -1, HORIZON),
        goal[:, :, None].expand(-1, -1, HORIZON),
    ], dim=1)
    scheduler.set_timesteps(steps)
    sample = torch.randn(n, 7, HORIZON, device=start.device)
    with torch.no_grad():
        for time in scheduler.timesteps:
            times = torch.full((n,), int(time), device=sample.device, dtype=torch.long)
            clean = model(torch.cat([sample, condition], dim=1), times).sample
            sample = scheduler.step(clean, time, sample).prev_sample
    paths = sample.transpose(1, 2).contiguous()
    paths[:, 0] = start
    paths[:, -1] = goal
    return paths


def load_bundle(path=CHECKPOINT):
    """Load the U-Net once and reuse it across planning calls."""
    import torch

    path = Path(path)
    cached = getattr(load_bundle, "cache", None)
    if cached is not None and cached["path"] == str(path):
        return cached
    if not path.is_file():
        raise FileNotFoundError(path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = build_unet()
    model.load_state_dict(blob["model"])
    model.eval()
    bundle = {
        "path": str(path),
        "model": model,
        "scheduler": make_scheduler("ddim"),
        "lo": np.asarray(blob["lo"], dtype=np.float32),
        "hi": np.asarray(blob["hi"], dtype=np.float32),
    }
    load_bundle.cache = bundle
    return bundle


def plan_with_diffusion(env, q_goal, q_start=None, *, held_object: Optional[str] = None,
                        T_obj_tcp: Optional[np.ndarray] = None, gripper: float = 0.0,
                        check_step: float = 0.05, seed: int = 0, n_samples: int = 16,
                        batches: int = 4, checkpoint=CHECKPOINT) -> MotionResult:
    """Sample diffusion trajectories and return the shortest one this scene accepts."""
    try:
        import torch
    except ImportError:
        return MotionResult(status="unreachable", phase="transport",
                            reason="torch and diffusers are not installed")
    try:
        bundle = load_bundle(checkpoint)
    except FileNotFoundError:
        return MotionResult(
            status="unreachable", phase="transport",
            reason="no diffusion checkpoint; run scripts/train_diffusion_planner.py",
        )

    state = env.get_state()
    torch.manual_seed(int(seed) + 1)
    try:
        env.set_gripper(gripper)
        q_start = env.arm_q if q_start is None else np.asarray(q_start, dtype=np.float64)
        q_goal = np.asarray(q_goal, dtype=np.float64)

        def blocked(q):
            env.set_arm_q(q)
            if held_object is not None:
                env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
            return any(c["dist"] <= DIST_TOL for c in env.forbidden_contacts(held_object))

        if blocked(q_start):
            return MotionResult(status="collision", reason="start configuration is in collision",
                                phase="transport")
        if blocked(q_goal):
            return MotionResult(status="collision", reason="goal configuration is in collision",
                                phase="transport")

        start = torch.tensor(normalize_q(q_start, bundle["lo"], bundle["hi"])).view(1, 7)
        goal = torch.tensor(normalize_q(q_goal, bundle["lo"], bundle["hi"])).view(1, 7)
        best = None
        best_length = None
        drawn = 0
        for batch in range(batches):
            torch.manual_seed(int(seed) + 1 + batch * 17)
            drawn_norm = sample_trajectories(
                bundle["model"], bundle["scheduler"], start, goal, n_samples,
            )
            drawn += n_samples
            def segment_blocked(qa, qb):
                start_q = np.asarray(qa, dtype=np.float64)
                delta = np.asarray(qb, dtype=np.float64) - start_q
                count = max(1, int(np.ceil(float(np.linalg.norm(delta)) / check_step)))
                for step_index in range(1, count + 1):
                    if blocked(start_q + delta * (step_index / count)):
                        return True
                return False

            for row_index, row in enumerate(drawn_norm.cpu().numpy()):
                joints = denormalize_q(row, bundle["lo"], bundle["hi"])
                smoothed = shortcut_path(
                    joints, segment_blocked, np.random.default_rng(seed + batch * 100 + row_index), 40,
                )
                dense = densify_path(smoothed, check_step)
                if any(blocked(q) for q in dense):
                    continue
                length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
                if best_length is None or length < best_length:
                    best = dense
                    best_length = length
            if best is not None:
                break
        if best is None:
            return MotionResult(
                status="unreachable", phase="transport",
                reason=f"diffusion drew {drawn} trajectories, none collision-free",
                extra={"samples": drawn, "planner": "diffusion-unet1d"},
            )
        return MotionResult(
            status="success",
            joint_traj=best,
            gripper_cmds=np.full(len(best), gripper, dtype=np.float64),
            phase="transport",
            extra={"samples": drawn, "length": best_length, "planner": "diffusion-unet1d"},
        )
    finally:
        env.set_state(state)
