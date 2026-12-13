#!/usr/bin/env python3
"""Demo: cups and a bowl go into the rack face down; a plate (optional) stays upright.

Runs the full pipeline on one scene: grasp candidates from ``dish_arrange.grasp``
(side grasps with a pitched approach, so the wrist can roll the object over), rack
goals from ``dish_arrange.arrangement`` (open containers inverted, facing the robot),
and Soumya's RRT pick-and-place coordinator ``run_episode``. The coordinator turns a cup
whose handle side is blocked, then plans each object against the scene after the
previous one is seated.

    python scripts/demo_facing_down.py                 # one reset, 2 cups + bowl
    python scripts/demo_facing_down.py --seeds 5       # five resets, summary table
    python scripts/demo_facing_down.py --plate         # add a plate (kept upright), 4 slots
    python scripts/demo_facing_down.py --mug-id 1a97f3c8 --grasp-mode simulator  # one NDF mug with LNDF
    MUJOCO_GL=egl python scripts/demo_facing_down.py --video out/facing_down.mp4   # GPU node
    scripts/render_cpu.sh python scripts/demo_facing_down.py --video out/facing_down.mp4 --render-size 240x320 --every 5
                                                       # any node: Mesa software EGL (needs conda-forge mesalib)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dish_arrange.grasp as grasp  # noqa: E402
from dish_arrange.arrangement import target_orientation  # noqa: E402
from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.planning.episode import run_episode  # noqa: E402
from dish_arrange.rack import RackConfig  # noqa: E402
from dish_arrange.scene import ObjectSpec, SceneConfig  # noqa: E402


def cup_rack(n_slots: int = 3) -> RackConfig:
    """Rack variant for inverted cups.

    A horizontal side grasp leaves the hand level with the grasp point at release, so the
    20 cm wide hand must fit between tine rows (slot_spacing 0.24 > 0.21 hand + margin), the
    wrist must hang over the table rather than the base grid (narrow tray, 0.16), and there
    is no rim on the approach side (open tray). Tines are unchanged.
    """
    return RackConfig(n_slots=n_slots, slot_spacing=0.24, slot_width=0.16, rim_height=0.0,
                      pos=(0.50, -0.30, 0.0), yaw=0.0)


def demo_scene(plate: bool = False) -> SceneConfig:
    objs = [
        # Tall cups (>= 12.5 cm) can be flipped: see grasp/scripted.py for the clearance arithmetic.
        ObjectSpec("cup_0", "simple_cup", mass=0.15, rgba=(0.90, 0.55, 0.25, 1.0), radius=0.035, height=0.13),
        ObjectSpec("cup_1", "simple_cup", mass=0.13, rgba=(0.25, 0.45, 0.75, 1.0), radius=0.032, height=0.14),
        # A 5 cm bowl cannot be inverted by a rigid grasp with this hand (hand/wrist would be
        # below the table at pickup or below the rack base at release); it stays upright.
        ObjectSpec("bowl_0", "bowl", mass=0.18, rgba=(0.20, 0.55, 0.40, 1.0), radius=0.035, height=0.05),
    ]
    n_slots = 3
    if plate:
        objs.append(ObjectSpec("plate_0", "plate", mass=0.22, rgba=(0.88, 0.88, 0.90, 1.0)))
        n_slots = 4
    return SceneConfig(objects=objs, rack=cup_rack(n_slots), name="facing_down" + ("_plate" if plate else ""),
                       spawn_region=(0.28, 0.60, 0.10, 0.45), spawn_min_gap=0.06)


def facing(env, object_id: str) -> str:
    z_axis = env.T_world_obj(object_id)[:3, 2]
    if z_axis[2] < -0.9:
        return "down"
    if z_axis[2] > 0.9:
        return "up"
    return "tilted"


class StateLog:
    """Log ``qpos`` at every control step (cheap, headless) so the episode can be replayed
    anywhere with ``scripts/replay.py`` (interactive viewer or video)."""

    def __init__(self, env):
        self.env, self.qpos = env, []
        self._step = env.step

    def __enter__(self):
        self.qpos.append(self.env.data.qpos.copy())

        def step(*a, **k):
            obs = self._step(*a, **k)
            self.qpos.append(self.env.data.qpos.copy())
            return obs
        self.env.step = step
        return self

    def __exit__(self, *exc):
        self.env.step = self._step

    def save(self, path, cfg, seed, extra=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, qpos=np.stack(self.qpos), control_dt=self.env.control_dt,
                            scene_json=cfg.to_json(), seed=seed, extra=json.dumps(extra or {}, default=str))


class LiveViewer:
    """Show the episode in MuJoCo's interactive viewer while it runs (needs a display;
    on macOS run with ``mjpython``)."""

    def __init__(self, env, every: int = 2, speed: float = 2.0):
        self.env, self.every, self.n = env, every, 0
        self.speed = speed
        self._step = env.step
        self.viewer = None

    def __enter__(self):
        import mujoco.viewer
        self.viewer = mujoco.viewer.launch_passive(self.env.model, self.env.data)
        self.viewer.__enter__()

        def step(*a, **k):
            obs = self._step(*a, **k)
            self.n += 1
            if self.n % self.every == 0 and self.viewer.is_running():
                self.viewer.sync()
                time.sleep(self.env.control_dt * self.every / self.speed)
            return obs
        self.env.step = step
        return self

    def __exit__(self, *exc):
        self.env.step = self._step
        self.viewer.__exit__(*exc)


class Recorder:
    """Grab a frame every ``every`` control steps while the episode executes.

    ``cameras`` may name several scene cameras; their images are tiled side by side.
    """

    def __init__(self, env, cameras, every: int = 3):
        self.env, self.every, self.n = env, every, 0
        self.cameras = [cameras] if isinstance(cameras, str) else list(cameras)
        self.frames = []
        self._step = env.step

    def grab(self):
        imgs = [self.env.render(c) for c in self.cameras]
        if any(i is None for i in imgs):
            return None
        return np.concatenate(imgs, axis=1) if len(imgs) > 1 else imgs[0]

    def __enter__(self):
        def step(*a, **k):
            obs = self._step(*a, **k)
            self.n += 1
            if self.n % self.every == 0:
                frame = self.grab()
                if frame is not None:
                    self.frames.append(frame)
            return obs
        self.env.step = step
        return self

    def __exit__(self, *exc):
        self.env.step = self._step


def run(env, seed: int, budget: int, mode: str, recorder=None, hooks=()) -> dict:
    """``hooks`` are context managers (StateLog, LiveViewer) entered around the episode."""
    env.reset(seed=seed)
    wanted = {oid: target_orientation(env, oid) for oid in env.object_ids}
    t0 = time.perf_counter()

    def stages():
        # The turn-then-side-grasp recovery runs inside run_episode, before each place.
        out = run_episode(env, budget=budget, mode=mode)
        return out.get("regrasps", []), out

    from contextlib import ExitStack

    with ExitStack() as stack:
        for h in list(hooks) + ([recorder] if recorder is not None else []):
            stack.enter_context(h)
        regrasps, out = stages()
    wall = time.perf_counter() - t0
    rows = []
    for oid in env.object_ids:
        win = next((a for a in reversed(out["attempts"]) if a["object"] == oid and a["ok"]), None)
        T = env.T_world_obj(oid)
        tilt = float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), -1.0, 1.0))))
        rows.append(dict(object=oid, wanted=wanted[oid], facing=facing(env, oid), slot=win["slot"] if win else None,
                         grasp=win["grasp"] if win else None, tilt_deg=round(tilt, 1),
                         supports=env.object_supports(oid), stable=out["stable"].get(oid, False)))
    expected_facing = {"inverted": "down", "upright": "up"}
    ok = out["success"] and all(
        r["facing"] == expected_facing[r["wanted"]] and r["stable"] for r in rows)
    return dict(seed=seed, success=out["success"], orientation_ok=ok, order=out["order"], regrasps=regrasps,
                budget_used=out["budget_used"], retries=out["retries"], plan_s=out["plan_s"],
                wall_s=wall, failure=out["failure"], reason=out["reason"], objects=rows,
                attempts=[{k: v for k, v in a.items() if k != "placed_before"} for a in out["attempts"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--mode", default="joint", choices=["joint", "greedy"])
    objects = ap.add_mutually_exclusive_group()
    objects.add_argument("--plate", action="store_true")
    objects.add_argument("--mug-id", help="Use one NDF mug (full ID or unique prefix) in the demo rack scene")
    ap.add_argument("--grasp-mode", choices=("simulator", "simulator_recognition", "camera", "scripted"), default=grasp.GRASP_MODE,
                    help="Override the grasp module's mode for this run")
    ap.add_argument("--video", type=str, default="", help="mp4 path; needs a GL context (MUJOCO_GL=egl on a GPU node)")
    ap.add_argument("--camera", default="front,rack_cam", help="comma-separated scene cameras, tiled side by side")
    ap.add_argument("--render-size", default="480x640", help="HxW of each camera image")
    ap.add_argument("--every", type=int, default=3, help="record every N-th control step (50 Hz control)")
    ap.add_argument("--json", type=str, default="", help="write per-seed results here")
    ap.add_argument("--record", type=str, default="", help="save qpos of every control step (first seed) to this .npz for scripts/replay.py")
    ap.add_argument("--live", action="store_true", help="show the episode in the MuJoCo viewer (needs a display)")
    ap.add_argument("--speed", type=float, default=2.0,
                    help="live viewer speed relative to simulation time (default: %(default)gx)")
    args = ap.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        ap.error("--speed must be a positive finite number")
    grasp.GRASP_MODE = args.grasp_mode

    if args.mug_id:
        # The wider demo rack reaches into the usual NDF spawn area. Keep the mug
        # on the clear table so an episode starts with a pickup from the table.
        cfg = SceneConfig.ndf([args.mug_id], rack=cup_rack(), spawn_region=(0.30, 0.65, 0.23, 0.45))
    else:
        cfg = demo_scene(plate=args.plate)
    h, w = (int(v) for v in args.render_size.lower().split("x"))
    env = DishArrangeEnv(cfg, seed=args.seed0, render_size=(h, w))
    print(f"scene {cfg.name}: {', '.join(env.object_ids)}; rack {cfg.rack.n_slots} slots x {cfg.rack.slot_spacing} m")
    if args.grasp_mode == "simulator_recognition":
        print("grasp source: camera classification, simulator cloud and pose, manual LNDF")
    elif args.grasp_mode == "camera":
        print("grasp source: camera recognition and manual LNDF for upright mugs and bowls")
    elif args.mug_id and args.grasp_mode != "scripted":
        print(f"grasp source: manual LNDF ({args.grasp_mode}); mug {env.assets['mug_0'].meta['full_id']}", flush=True)
    else:
        print("grasp source: scripted", flush=True)
    for oid in env.object_ids:
        print(f"  {oid:8s} kind={env.assets[oid].kind:10s} target orientation: {target_orientation(env, oid)}")

    results = []
    for i in range(args.seeds):
        seed = args.seed0 + i
        recorder = Recorder(env, args.camera.split(","), every=args.every) if (args.video and i == 0) else None
        hooks = []
        if args.live:
            hooks.append(LiveViewer(env, speed=args.speed))
        statelog = StateLog(env) if (args.record and i == 0) else None
        if statelog is not None:
            hooks.append(statelog)
        r = run(env, seed, args.budget, args.mode, recorder, hooks=hooks)
        if statelog is not None:
            statelog.save(args.record, cfg, seed, extra={k: r[k] for k in ("success", "orientation_ok", "order", "objects")})
            print(f"  recorded {len(statelog.qpos)} control steps to {args.record}")
        results.append(r)
        print(f"\nseed {seed}: success={r['success']} orientation_ok={r['orientation_ok']} order={r['order']} "
              f"budget={r['budget_used']} retries={r['retries']} plan={r['plan_s']:.1f}s wall={r['wall_s']:.1f}s")
        for row in r["objects"]:
            print(f"  {row['object']:8s} wanted={row['wanted']:8s} facing={row['facing']:6s} tilt={row['tilt_deg']:5.1f} "
                  f"slot={row['slot']} grasp={row['grasp']} supports={row['supports']} stable={row['stable']}")
        if not r["success"]:
            print(f"  failure={r['failure']}: {r['reason']}")
        for a in r["attempts"]:
            if not a["ok"] and a.get("status") != "infeasible":
                print(f"    - retry {a['object']} {a.get('slot')} {a.get('grasp')}: {a.get('status')} {a.get('reason')}")
        if recorder is not None:
            if recorder.frames:
                import imageio.v2 as imageio
                Path(args.video).parent.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(args.video, recorder.frames, fps=int(50 / recorder.every), quality=8)
                imageio.imwrite(str(Path(args.video).with_suffix(".final.png")), recorder.grab())
                print(f"  wrote {args.video} ({len(recorder.frames)} frames)")
            else:
                print("  no frames: env.render() returned None (no GL context here)")

    n_ok = sum(r["orientation_ok"] for r in results)
    print(f"\n{n_ok}/{args.seeds} episodes: every object placed, stable, and in its target orientation")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=1, default=str))
    if n_ok < args.seeds:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
