#!/usr/bin/env python3
"""Week 4 evaluation: grasp generator x coordinator x perception, on held-out scenes.

Each scene has three TEST utensils (a cup or mug, a bowl, a plate; never demonstrated),
random table poses, and fixed upright rack-slot goals. Seeds 100.. are disjoint from the
development seeds 0-9 used while building the system.

    python scripts/eval_utensils.py run --grasp lndf --loop closed --obs depth --scenes 30
    python scripts/eval_utensils.py run --grasp heuristic --loop open --obs depth --scenes 30
    python scripts/eval_utensils.py report            # markdown table from outputs/lndf_utensils/eval/*.json

Factors
  --grasp  lndf       LNDF (pretrained, frozen) conditioned on category demos, size-normalized
           heuristic  classical point-cloud rim pinch (circle fit to the rim ring, no learning)
  --loop   closed     execution checks + fallbacks + guarded release (planning/fallback.py)
           open       same planning ladder, plan executed once open-loop, no recovery
  --obs    gt         simulator surface samples (full cloud, no noise)
           depth      fused segmented depth from the 'front' and 'side' cameras + 1.5 mm noise
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.grasp import lndf as LN  # noqa: E402
from dish_arrange.grasp import propose_grasps  # noqa: E402
from dish_arrange.planning import fallback as F  # noqa: E402
from dish_arrange.planning import metrics as M  # noqa: E402
from dish_arrange.assets import list_ndf_mugs  # noqa: E402
from dish_arrange.scene import ObjectSpec, SceneConfig  # noqa: E402
from dish_arrange.utensils import classify_grasp, utensil_spec  # noqa: E402
from lndf_utensils import RACK, SPAWN_REGION, episode_designs, fixed_goals  # noqa: E402

OUT = ROOT / "outputs/lndf_utensils/eval"


def run(args):
    LN.set_observation(args.obs)
    name = f"{args.grasp}_{args.loop}_{args.obs}" + ("_shapenet" if args.objects == "shapenet" else "")
    out_dir = OUT.parent / args.outdir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    rows = json.loads(path.read_text()) if path.exists() and not args.fresh else []
    rows = [r for r in rows if "error" not in r]        # retry crashed scenes on resume
    done = {r["seed"] for r in rows}
    for seed in range(args.start, args.start + args.scenes):
        if seed in done:
            continue
        if args.objects == "shapenet":
            # Two real ShapeNet mugs (NDF set, ~14 cm wide at scale 0.3) into the two end slots.
            mugs = list_ndf_mugs()
            rng = np.random.default_rng(seed)
            designs = [m[:8] for m in rng.choice(mugs, 2, replace=False)]
            specs = [ObjectSpec(f"obj_{i}", "ndf_mug", mug_id=d) for i, d in enumerate(designs)]
            env = DishArrangeEnv(SceneConfig(objects=specs, rack=RACK, spawn_region=SPAWN_REGION,
                                             name=f"eval_{seed}"), seed=seed)
            env.reset(seed=seed)
            goals = [F.Goal(oid, env.rack_slot_poses(oid, orientation="upright")[f"slot_{2 * k}"], yaw_free=True,
                            slot=f"slot_{2 * k}") for k, oid in enumerate(env.object_ids)]
        else:
            designs = episode_designs(seed)
            specs = [utensil_spec(f"obj_{i}", d) for i, d in enumerate(designs)]
            env = DishArrangeEnv(SceneConfig(objects=specs, rack=RACK, spawn_region=SPAWN_REGION,
                                             name=f"eval_{seed}"), seed=seed)
            env.reset(seed=seed)
            goals = fixed_goals(env, env.object_ids)
        predicted = {}

        def source(env_, oid, rnd, exclude):
            t0 = time.perf_counter()
            # One grasp entry point for the team pipeline; the heuristic is deterministic, so one round.
            gs = propose_grasps(env_, oid, n=6, method=args.grasp, seed=rnd, exclude=exclude) \
                if args.grasp == "lndf" or rnd == 0 else []
            predicted.setdefault(oid, []).append(dict(
                round=rnd, seconds=round(time.perf_counter() - t0, 1),
                labels=[classify_grasp(env_.assets[oid], g.T_obj_tcp) if "category" in env_.assets[oid].meta
                        else None for g in gs],
                scores=[round(float(g.score), 4) for g in gs]))
            return gs

        budget = F.Budget(closed_loop=(args.loop == "closed"))
        buf = io.StringIO()
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(buf):
                out = F.run_fixed_goals(env, goals, source, budget)
        except Exception as e:  # noqa: BLE001  record and continue: one crash must not end the run
            rows.append(dict(seed=seed, designs=designs, error=f"{type(e).__name__}: {e}"))
            path.write_text(json.dumps(rows, indent=1, default=str))
            print(f"seed {seed}: ERROR {e}", flush=True)
            continue
        log = out["log"]
        objects = []
        for oid, design in zip(env.object_ids, designs):
            f = out["final"][oid]
            mine = [r for r in log if r.get("object") == oid]
            execs = [r for r in mine if r["event"] in ("place", "lift", "hold", "carry")
                     and (r["event"] == "place" or not r["ok"])]
            exec_grasps = [r["grasp"] for r in mine if r["event"] == "place"]
            first = next((r for r in mine if r["event"] in ("place", "lift", "hold", "carry")), None)
            placed = bool(f["seated"]) and f["goal_err_mm"] < 30
            res = out["objects"].get(oid, {})
            used = res.get("grasp")
            label = used.split("_")[-1] if used and args.grasp == "lndf" else None
            if used and args.grasp == "heuristic":
                label = predicted.get(oid, [{}])[0].get("labels", [None])[0]
            objects.append(dict(
                object=oid, design=design, category=design.split("_")[0] if args.objects == "utensils" else "shapenet",
                placed=placed,
                first_try=placed and len(execs) == 1, executions=len(execs),
                plans=sum(1 for r in mine if r["event"] in ("plan", "replan")),
                drops=sum(1 for r in mine if r["event"] == "carry" and not r["ok"]),
                lift_fail=sum(1 for r in mine if r["event"] == "lift" and not r["ok"]),
                hang_putback=sum(1 for r in mine if r["event"] == "hold" and not r["ok"]),
                release_stuck=sum(1 for r in mine if r["event"] == "release" and not r["ok"]),
                lndf_rounds=sum(1 for r in mine if r["event"] == "grasps"),
                executed_grasps=exec_grasps, executed_label=label,
                predicted=predicted.get(oid, []), goal_err_mm=f["goal_err_mm"], tilt_deg=f.get("tilt_deg"),
                failure=None if placed else res.get("reason", ""),
                metrics=M.object_metrics(log, oid, f, res)))
        row = dict(seed=seed, designs=designs, success=all(o["placed"] for o in objects), objects=objects,
                   plans=out["plans"], executions=out["executions"], seconds=round(time.perf_counter() - t0, 1),
                   plan_seconds=round(sum(r.get("plan_s", 0) for r in log), 1), stuck=out.get("stuck"),
                   free_hand=sum(1 for r in log if r["event"] == "free_hand"))
        rows.append(row)
        path.write_text(json.dumps(rows, indent=1, default=str))
        print(f"{name} seed {seed}: {sum(o['placed'] for o in objects)}/{len(objects)} placed, "
              f"{row['executions']} exec, {row['seconds']:.0f}s", flush=True)
    print(f"wrote {path}")


def report(args):
    lines = []
    out_dir = OUT.parent / args.outdir
    files = sorted(out_dir.glob("*.json"))
    head = ("| grasp | loop | obs | scenes | episode success | objects placed | first-try | rim grasps "
            "| executions / object | drops | stuck on gripper | crashes | s / scene |")
    lines += [head, "|" + "---|" * 13]
    per_cat = {}
    for p in files:
        rows = [r for r in json.loads(p.read_text())]
        ok_rows = [r for r in rows if "objects" in r]
        objs = [o for r in ok_rows for o in r["objects"]]
        if not objs:
            continue
        g, l, o, *extra = p.stem.split("_")
        o = " ".join([o] + extra)
        n = len(objs)
        rim = [x["executed_label"] == "rim" for x in objs if x["executed_label"]]
        lines.append(
            f"| {g} | {l} | {o} | {len(ok_rows)} | {sum(r['success'] for r in ok_rows)}/{len(ok_rows)} "
            f"| {sum(x['placed'] for x in objs)}/{n} | {sum(x['first_try'] for x in objs)}/{n} "
            f"| {sum(rim)}/{len(rim)} | {np.mean([x['executions'] for x in objs]):.2f} "
            f"| {sum(x['drops'] for x in objs)} | {sum(1 for r in ok_rows if r.get('stuck'))} "
            f"| {len(rows) - len(ok_rows)} "
            f"| {np.mean([r['seconds'] for r in ok_rows]):.0f} |")
        for x in objs:
            per_cat.setdefault(p.stem, {}).setdefault(x["category"], []).append(x["placed"])
    lines += ["", "Objects placed by category:", "", "| config | cup | mug | bowl | plate |", "|---|---|---|---|---|"]
    for k, v in per_cat.items():
        cells = [f"{sum(v[c])}/{len(v[c])}" if c in v else "-" for c in ("cup", "mug", "bowl", "plate")]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    full = []
    for p in files:
        rows = [r for r in json.loads(p.read_text()) if "objects" in r]
        objs = [o["metrics"] for r in rows for o in r["objects"] if "metrics" in o]
        if objs and len(objs) == sum(len(r["objects"]) for r in rows):
            full.append((p.stem, M.summarize(objs, rows)))
    if full:
        lines += ["", "All metrics (proposal list):", "", M.markdown(full)]
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--grasp", choices=("lndf", "heuristic"), default="lndf")
    r.add_argument("--loop", choices=("closed", "open"), default="closed")
    r.add_argument("--obs", choices=("gt", "depth"), default="depth")
    r.add_argument("--scenes", type=int, default=30)
    r.add_argument("--start", type=int, default=100)
    r.add_argument("--fresh", action="store_true")
    r.add_argument("--outdir", default="eval", help="folder under outputs/lndf_utensils")
    r.add_argument("--objects", choices=("utensils", "shapenet"), default="utensils",
                   help="shapenet: two real ShapeNet mugs per scene instead of three TEST utensils")
    rp = sub.add_parser("report")
    rp.add_argument("--outdir", default="eval")
    args = p.parse_args()
    {"run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
