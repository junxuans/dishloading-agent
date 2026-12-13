#!/usr/bin/env python3
"""Hard rack scenes where an early slot choice can block a later object: greedy versus joint.

Scene families (TEST utensils only, never demonstrated; open-ended rack, no rim):
  ends3   3 slots, 13.5-14.5 cm pitch: two wide dishes (large bowl / coupe plate) that only fit an
          end slot shifted outward, plus one small dish that fits anywhere.
  ends4   4 slots, 13-14 cm pitch: two wide dishes + two small ones.
  mixed4  4 slots, 14-15 cm pitch: one wide dish, a mid-size bowl or side plate that fits a middle
          slot only when centred, and two cups / mugs (handles must avoid the tines).
A scene is kept only if a collision-free arrangement exists (checked with the oracle).
Seeds 200.. are the held-out set; nothing was tuned on them.

    python scripts/hard_scenes.py select --scenes 30                 # selection only (no robot): feasibility
    python scripts/hard_scenes.py run --mode joint --scenes 30       # execute with the coordinator
    python scripts/hard_scenes.py run --mode greedy --scenes 30
    python scripts/hard_scenes.py report

Modes: greedy (objects in scene order, each takes its own best slot given those already placed),
greedy_big (same, largest object first: a stronger greedy), joint (best complete arrangement).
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

from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.planning import arrange as A  # noqa: E402
from dish_arrange.planning import metrics as M  # noqa: E402
from dish_arrange.rack import RackConfig  # noqa: E402
from dish_arrange.scene import SceneConfig  # noqa: E402
from dish_arrange.utensils import utensil_spec  # noqa: E402

OUT = ROOT / "outputs/hard_scenes"
WIDE = ("bowl_large_test", "plate_coupe_test")
MID = ("bowl_conical_test", "bowl_small_test", "plate_side_test")
SMALL = ("cup_flared_test", "cup_slim_test", "cup_round_test", "mug_tapered_test", "mug_belly_test",
         "mug_slim_tall_test")
FAMILIES = ("ends3", "ends4", "mixed4")
SPAWN = (0.28, 0.70, 0.0, 0.52)


def scene_config(seed: int):
    """(SceneConfig, family) for a hard scene; deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    fam = FAMILIES[seed % len(FAMILIES)]
    if fam == "ends3":
        designs = [str(rng.choice(WIDE)), str(rng.choice(WIDE)), str(rng.choice(SMALL + MID))]
        rack = RackConfig(n_slots=3, slot_spacing=float(rng.uniform(0.135, 0.145)), rim_height=0.0,
                          pos=(0.48, -0.36, 0.0))
    elif fam == "ends4":
        designs = [str(rng.choice(WIDE)), str(rng.choice(WIDE)), str(rng.choice(SMALL)), str(rng.choice(SMALL))]
        rack = RackConfig(n_slots=4, slot_spacing=float(rng.uniform(0.13, 0.14)), rim_height=0.0,
                          pos=(0.44, -0.38, 0.0))
    else:
        designs = [str(rng.choice(WIDE)), str(rng.choice(MID)), str(rng.choice(SMALL)), str(rng.choice(SMALL))]
        rack = RackConfig(n_slots=4, slot_spacing=float(rng.uniform(0.14, 0.15)), rim_height=0.0,
                          pos=(0.44, -0.40, 0.0))
    rng.shuffle(designs)
    specs = [utensil_spec(f"obj_{i}", d) for i, d in enumerate(designs)]
    cfg = SceneConfig(objects=specs, rack=rack, spawn_region=SPAWN, name=f"hard_{seed}")
    return cfg, fam, designs


def build(seed: int):
    cfg, fam, designs = scene_config(seed)
    env = DishArrangeEnv(cfg, seed=seed)
    for k in range(5):                      # wide dishes may not fit the first spawn draw
        try:
            env.reset(seed=seed + 1000 * k)
            break
        except RuntimeError:
            if k == 4:
                raise
    return env, fam, designs


def order_for(env, mode):
    ids = list(env.object_ids)
    if mode == "greedy_big":
        ids.sort(key=lambda o: -env.assets[o].meta["max_radius"])
    return ids


def cmd_select(args):
    """Selection only: does each mode's first plan avoid collisions (oracle)?"""
    rows = []
    for seed in range(args.start, args.start + args.scenes):
        env, fam, designs = build(seed)
        oracle = A.Oracle(env)
        t0 = time.perf_counter()
        table = {o: A.candidates(env, o, oracle=oracle) for o in env.object_ids}
        cand_s = time.perf_counter() - t0
        row = dict(seed=seed, family=fam, designs=designs, spacing=round(env.cfg.rack.slot_spacing, 3),
                   candidates=sum(len(v) for v in table.values()),
                   feasible_candidates=sum(1 for v in table.values() for c in v if not c.collide),
                   candidate_s=round(cand_s, 1))
        for mode in ("greedy", "greedy_big", "joint"):
            t1 = time.perf_counter()
            order = order_for(env, mode)
            if mode == "joint":
                ch = A.joint(order, table, oracle, n=1)
                ch = ch[0] if ch else None
            else:
                ch = A.greedy(order, table, oracle)
            row[mode] = dict(feasible=bool(ch and ch.feasible and len(ch.cands) == len(order)),
                             energy=round(ch.energy, 2) if ch else None, plan=ch.describe() if ch else "",
                             pair_hits=ch.pair_hits if ch else [], s=round(time.perf_counter() - t1, 2))
        rows.append(row)
        print(f"seed {seed} {fam:6s} sp={row['spacing']:.3f} {designs}: " + "  ".join(
            f"{m}={'ok' if row[m]['feasible'] else 'BLOCKED'}" for m in ("greedy", "greedy_big", "joint")),
            flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "select.json").write_text(json.dumps(rows, indent=1, default=str))
    n = len(rows)
    for m in ("greedy", "greedy_big", "joint"):
        print(f"{m:10s}: collision-free first plan in {sum(r[m]['feasible'] for r in rows)}/{n} scenes")


def cmd_run(args):
    from dish_arrange.grasp import lndf as LN
    from dish_arrange.grasp import propose_grasps
    from dish_arrange.planning import fallback as F

    LN.set_observation(args.obs)
    name = f"{args.mode}_{args.grasp}_{args.obs}"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"run_{name}{'__' + args.part if args.part else ''}.json"   # parts run in parallel
    rows = json.loads(path.read_text()) if path.exists() and not args.fresh else []
    rows = [r for r in rows if "error" not in r]
    done = {r["seed"] for r in rows}
    for seed in range(args.start, args.start + args.scenes):
        if seed in done:
            continue
        env, fam, designs = build(seed)

        def source(env_, oid, rnd, exclude):
            if args.grasp == "heuristic" and rnd > 0:
                return []
            return propose_grasps(env_, oid, n=6, method=args.grasp, seed=rnd, exclude=exclude)

        budget = F.Budget(plans=200, executions=20)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                mode = "greedy" if args.mode.startswith("greedy") else "joint"
                out = A.run_selection(env, order_for(env, args.mode), mode, source, budget)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(seed=seed, family=fam, designs=designs, error=f"{type(e).__name__}: {e}"))
            path.write_text(json.dumps(rows, indent=1, default=str))
            print(f"seed {seed}: ERROR {e}", flush=True)
            continue
        objs = []
        for oid, design in zip(env.object_ids, designs):
            m = M.object_metrics(out["log"], oid, out["final"][oid], out["objects"].get(oid),
                                 out["predicted"].get(oid))
            objs.append(dict(object=oid, design=design, **m))
        row = dict(seed=seed, family=fam, designs=designs, success=out["success"], objects=objs,
                   initial=out["initial"], plans=out["plans"], executions=out["executions"],
                   select_s=out["select_s"], seconds=out["seconds"], stuck=out["stuck"],
                   plan_seconds=round(sum(o["plan_s"] for o in objs), 1),
                   goals=[r for r in out["log"] if r["event"] == "goal"])
        rows.append(row)
        path.write_text(json.dumps(rows, indent=1, default=str))
        print(f"{name} seed {seed} {fam}: {sum(o['placed'] for o in objs)}/{len(objs)} placed, "
              f"first plan {'ok' if out['initial'] and out['initial']['feasible'] else 'BLOCKED'}, "
              f"{out['executions']} exec, {out['seconds']:.0f}s", flush=True)
    print(f"wrote {path}")


def cmd_report(args):
    lines = ["# Hard scenes: greedy vs joint arrangement selection", ""]
    sel = OUT / "select.json"
    if sel.exists():
        rows = json.loads(sel.read_text())
        lines += ["## Selection only (oracle collision energy, no robot)", "",
                  "| family | scenes | greedy (scene order) | greedy (largest first) | joint |", "|---|---|---|---|---|"]
        for fam in FAMILIES + ("all",):
            rr = [r for r in rows if fam == "all" or r["family"] == fam]
            if rr:
                lines.append(f"| {fam} | {len(rr)} | " + " | ".join(
                    f"{sum(r[m]['feasible'] for r in rr)}/{len(rr)}" for m in ("greedy", "greedy_big", "joint")) + " |")
        lines.append("")
    groups = {}
    for p in sorted(OUT.glob("run_*.json")):
        groups.setdefault(p.stem[4:].split("__")[0], []).extend(
            r for r in json.loads(p.read_text()) if "objects" in r)
    runs = []
    for label, rows in groups.items():
        rows = list({r["seed"]: r for r in rows}.values())
        if rows:
            objs = [o for r in rows for o in r["objects"]]
            runs.append((label, M.summarize(objs, rows)))
        fams = {}
        for r in rows:
            fams.setdefault(r["family"], []).append(r)
        lines_f = ", ".join(f"{f} {sum(r['success'] for r in rr)}/{len(rr)}" for f, rr in sorted(fams.items()))
        runs[-1][1]["by_family"] = lines_f
    if runs:
        lines += ["## Executed (closed-loop coordinator, same grasps, planner and budget)", "", M.markdown(runs), "",
                  "Episode success by scene family:", ""]
        lines += [f"* {label}: {s.get('by_family', '')}" for label, s in runs]
        lines.append("")
    text = "\n".join(lines)
    (OUT / "report.md").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--scenes", type=int, default=30)
    s.add_argument("--start", type=int, default=200)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=("greedy", "greedy_big", "joint"), default="joint")
    r.add_argument("--grasp", choices=("lndf", "heuristic"), default="lndf")
    r.add_argument("--obs", choices=("gt", "depth"), default="depth")
    r.add_argument("--scenes", type=int, default=30)
    r.add_argument("--start", type=int, default=200)
    r.add_argument("--fresh", action="store_true")
    r.add_argument("--part", default="", help="suffix for a parallel shard's results file")
    sub.add_parser("report")
    args = p.parse_args()
    {"select": cmd_select, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
