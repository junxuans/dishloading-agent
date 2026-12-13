#!/usr/bin/env python3
"""Deterministically replay and record a winning agentic episode to ``.npz`` (playable with ``scripts/replay.py``).

    DISH_PLANNER_FIX=1 python scripts/record_agentic_episode.py \
        /path/to/session_dir --out out/demo/episode_5of5.npz

Then render to MP4:
    scripts/render_cpu.sh python scripts/replay.py out/demo/episode_5of5.npz \
        --video out/demo/episode_5of5.mp4 --camera front,rack_cam --render-size 320x480 --every 8
(or with MUJOCO_GL=egl on a GPU node at 480x640).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DISH_PLANNER_FIX", "1")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session_dir", type=Path, help="agentic session dir containing service/state.json and service/calls.jsonl")
    ap.add_argument("--episode", type=int, default=None, help="episode index (default: first_accept episode or last)")
    ap.add_argument("--varied-shapes", action="store_true", default=None,
                    help="override varied_shapes scene flag (default: auto-detected from state.json)")
    ap.add_argument("--out", type=Path, required=True, help="output .npz recording path")
    args = ap.parse_args()

    svc_dir = args.session_dir / "service"
    state = json.loads((svc_dir / "state.json").read_text())
    meta = state["meta"]
    ep = args.episode
    if ep is None:
        fa = state.get("first_accept")
        ep = int(fa["episode"]) if fa else int(state["episodes"][-1]["index"])

    calls = [json.loads(line) for line in (svc_dir / "calls.jsonl").read_text().splitlines() if line.strip()]
    actions = []
    attempt = 0
    for c in calls:
        if c["tool"] == "pick_place":
            attempt += 1
            if c["episode"] == ep and (c.get("summary") or "").startswith("executed"):
                actions.append(("pick_place", attempt, c["args"]))
        elif c["tool"] == "settle" and c["episode"] == ep:
            actions.append(("settle", attempt, c["args"]))

    print(f"Replaying {args.session_dir.name} episode {ep} (seed {meta['seed']}): {len(actions)} executed actions", flush=True)
    from dish_arrange.arrangement.agentic.service import RobotService
    from dish_arrange.arrangement.task_plan import StateLog

    sc = meta["scene"]
    varied = bool(sc.get("varied_shapes", False)) if args.varied_shapes is None else bool(args.varied_shapes)
    with tempfile.TemporaryDirectory() as tmp:
        svc = RobotService(arm="raw", seed=int(meta["seed"]), outdir=Path(tmp),
                           n_mugs=int(sc["mugs"]), n_bowls=int(sc["bowls"]), n_plates=int(sc["plates"]),
                           prescreen=bool(meta.get("prescreen", False)),
                           varied_shapes=varied)
        with StateLog(svc.env) as log:
            for kind, att, kw in actions:
                if kind == "pick_place":
                    svc.attempt = att - 1   # reproduces exact RRT seed = 1000*seed + 10*att
                    res = svc.t_pick_place(**kw)
                    print(f"  [att {att:2d}] {kw['object']:7s} ({kw['grasp']}): {res.get('_summary')}", flush=True)
                    if not res.get("executed"):
                        print(f"  WARNING: replay failed to execute: {res}", flush=True)
                elif kind == "settle":
                    res = svc.t_settle(**kw)
                    print(f"  [settle] {res.get('_summary')}", flush=True)
        j = svc.t_judge()
        print(f"Judge: accepted={j['accepted']} ({j['n_accepted']}/{j['n_objects']})", flush=True)
        for oid, o in j["objects"].items():
            print(f"  {oid:8s} placed={o['placed']} stable={o['stable']} in_band={o['in_band']} "
                  f"tilt={o['facing']['tilt_deg']:.1f} {o['facing']['opening']} sup={o['supports']}", flush=True)
        log.save(args.out, svc.env.cfg, int(meta["seed"]),
                 extra=dict(success=bool(j["accepted"]), orientation_ok=all(o["in_band"] for o in j["objects"].values()),
                            session=args.session_dir.name, episode=ep, judge=j))
        print(f"Saved {len(log.qpos)} control steps -> {args.out}", flush=True)
    return 0 if j["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
