#!/usr/bin/env python3
"""Replay a recorded episode (``demo_facing_down.py --record out/x.npz``) anywhere.

    python scripts/replay.py out/seed0.npz --live                 # interactive viewer (mjpython on macOS)
    python scripts/replay.py out/mug_a.npz out/mug_b.npz --live   # cycle through both scenes
    python scripts/replay.py out/seed0.npz --video out/seed0.mp4  # offline render (any GL backend)
    python scripts/replay.py out/seed0.npz --video out/seed0.mp4 --camera front,rack_cam --every 5

The recording holds the scene config and qpos at every control step, so no physics or
planning runs here: the viewer just plays the states, at the recorded 50 Hz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.scene import SceneConfig  # noqa: E402


def replay(recording, args, *, loop):
    """Play or export one recording. Return False if the user closed the viewer."""
    with np.load(recording, allow_pickle=False) as rec:
        cfg = SceneConfig.from_json(str(rec["scene_json"]))
        qpos, dt = rec["qpos"], float(rec["control_dt"])
        seed = int(rec["seed"])
        extra = json.loads(str(rec["extra"])) if "extra" in rec else {}
    h, w = (int(v) for v in args.render_size.lower().split("x"))
    env = DishArrangeEnv(cfg, render_size=(h, w))
    mugs = [asset.meta["full_id"] for asset in env.assets.values() if "full_id" in asset.meta]
    print(f"{recording}: scene {cfg.name}, {len(qpos)} steps ({len(qpos) * dt:.0f} s), seed {seed}, "
          f"result {extra.get('success')} / orientation_ok {extra.get('orientation_ok')}", flush=True)
    if mugs:
        print(f"  Mug IDs: {', '.join(mugs)}", flush=True)

    def show(i):
        env.data.qpos[:] = qpos[i]
        mujoco.mj_forward(env.model, env.data)

    if args.live:
        import mujoco.viewer
        show(0)
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            while viewer.is_running():
                for i in range(len(qpos)):
                    if not viewer.is_running():
                        return False
                    show(i)
                    viewer.sync()
                    time.sleep(dt / args.speed)
                if not loop:
                    return viewer.is_running()
    if args.video:
        import imageio.v2 as imageio
        cams = args.camera.split(",")
        frames = []
        for i in range(0, len(qpos), args.every):
            show(i)
            imgs = [env.render(c) for c in cams]
            if any(im is None for im in imgs):
                raise SystemExit("no GL context: use scripts/render_cpu.sh or MUJOCO_GL=egl on a GPU node")
            frames.append(np.concatenate(imgs, axis=1) if len(imgs) > 1 else imgs[0])
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(args.video, frames, fps=max(1, int(round(1 / (dt * args.every)))), quality=8)
        imageio.imwrite(str(Path(args.video).with_suffix(".final.png")), frames[-1])
        print(f"wrote {args.video} ({len(frames)} frames)")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recordings", nargs="+", type=Path, metavar="recording",
                    help="one episode, or multiple episodes to cycle through with --live")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--video", default="")
    ap.add_argument("--camera", default="front,rack_cam")
    ap.add_argument("--render-size", default="480x640")
    ap.add_argument("--every", type=int, default=3, help="use every N-th recorded step")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed for --live")
    args = ap.parse_args()
    if args.live and (not np.isfinite(args.speed) or args.speed <= 0):
        ap.error("--speed must be a positive finite number")
    if args.video and len(args.recordings) > 1:
        ap.error("--video takes one recording at a time")
    for recording in args.recordings:
        if not recording.is_file():
            ap.error(f"recording not found: {recording}")

    if args.live and len(args.recordings) > 1:
        from itertools import cycle

        for recording in cycle(args.recordings):
            if not replay(recording, args, loop=False):
                break
    else:
        for recording in args.recordings:
            replay(recording, args, loop=True)


if __name__ == "__main__":
    main()
