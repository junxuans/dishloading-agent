"""cuTAMP open-loop baseline on the two-mug and five-dish benchmark scenes.

Stages:
    # 1. CPU: export staged scene geometry + ranked grasp hypotheses
    python scripts/baseline_cutamp.py export  --setting full --seeds 0-4
    # 2. GPU (cutamp + cuRobo env): solve TAMP + cuRobo MotionGen -> plan pickle per seed
    python scripts/baseline_cutamp.py plan    --setting full --seeds 0-4 --particles 1024 --max-dur 120
    # 3. CPU: execute + judge both variants (cuRobo trajectories & our RRT-Connect planner)
    python scripts/baseline_cutamp.py execute --setting full --seeds 0-4
    # 4. Print summary table
    python scripts/baseline_cutamp.py report
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out" / "baselines"
CUT = OUT / "cutamp"


def seeds_of(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def cmd_export(args):
    from dish_arrange.arrangement.baselines.cutamp.export import export_scene
    for s in seeds_of(args.seeds):
        export_scene(args.setting, s)


def cmd_plan(args):
    import logging
    import torch
    from cutamp.config import TAMPConfiguration
    from dish_arrange.arrangement.baselines.cutamp.plan import run_scene
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("curobo").setLevel(logging.WARNING)
    gpu = torch.cuda.get_device_name(0)
    for s in seeds_of(args.seeds):
        scene = pickle.load(open(CUT / "scenes" / f"{args.setting}_seed{s}.pkl", "rb"))
        n = len(scene["object_ids"])
        n_plans = args.initial_plans or {1: 1, 2: 2, 3: 6, 4: 24}.get(n, 120)
        cfg = TAMPConfiguration(
            num_particles=args.particles, robot="panda", grasp_dof=6, num_opt_steps=args.opt_steps,
            max_loop_dur=args.max_dur, num_initial_plans=n_plans, cache_subgraphs=True,
            explored_state_check=False, curobo_plan=False, enable_visualizer=False,
            enable_experiment_logging=False, warmup_ik=True, warmup_motion_gen=True,
        )
        t0 = time.perf_counter()
        res = run_scene(scene, cfg, CUT / "robot", motion_tries=args.motion_tries, seed=s)
        res["gpu"] = gpu
        res["wall_s"] = time.perf_counter() - t0
        pdir = CUT / (args.plan_dir or "plans")
        pdir.mkdir(parents=True, exist_ok=True)
        with open(pdir / f"{args.setting}_seed{s}.pkl", "wb") as fh:
            pickle.dump(res, fh)
        p = res["plan"]
        print(f"[plan {args.setting} seed {s}] found={res['found']} t_first={res['t_first_s']} "
              f"t_total={res['t_total_s']:.1f}s motion_ok={p and p['motion']['ok']} "
              f"placed={p and p['motion']['placed']} on {gpu}", flush=True)


def cmd_execute(args):
    from dish_arrange.arrangement.baselines.cutamp.execute import run_variant
    rows = []
    for s in seeds_of(args.seeds):
        scene = pickle.load(open(CUT / "scenes" / f"{args.setting}_seed{s}.pkl", "rb"))
        pf = CUT / (args.plan_dir or "plans") / f"{args.setting}_seed{s}.pkl"
        if not pf.exists():
            print(f"[execute {args.setting} seed {s}] no plan file {pf}", flush=True)
            continue
        res = pickle.load(open(pf, "rb"))
        for variant in args.variants.split(","):
            rec = str(CUT / "exec" / f"{args.setting}_{variant}_seed{s}.npz") if args.record else None
            rows.append(run_variant(scene, res, variant, record=rec))
            OUT.mkdir(parents=True, exist_ok=True)
            out = OUT / f"cutamp_{args.setting}_s{args.seeds}{args.suffix}.json"
            out.write_text(json.dumps(rows, indent=1, default=float))
    print(f"wrote {OUT / f'cutamp_{args.setting}_s{args.seeds}{args.suffix}.json'}")


def cmd_report(args):
    """Per-seed summary table for cuTAMP+cuRobo and cuTAMP+RRT-Connect."""
    from dish_arrange.arrangement import policy
    for setting in ("mugs", "full"):
        f = OUT / f"cutamp_{setting}_s0-4{args.suffix}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        print(f"== {setting} ({f.name})")
        print("seed | cuTAMP+cuRobo: succ placed ok | cuTAMP+our planner: succ placed ok | t_first t_opt t_motion t_total")
        seeds = sorted({r["seed"] for r in rows})
        for sd in seeds:
            v = {r["variant"]: r for r in rows if r["seed"] == sd}
            cells = []
            for var in ("curobo", "ourplanner"):
                r = v.get(var)
                if r is None:
                    cells.append("  -  ")
                    continue
                k = policy.rescore_rows([r])["seeds"][0]
                cells.append(f"{int(k['success_band'])} {k['placed']}/{k['n']} {k['ok_band']}")
            ct = v.get("curobo", v.get("ourplanner", {})).get("cutamp", {})
            fmt = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
            print(f"  {sd} | {cells[0]} | {cells[1]} | "
                  f"{fmt(ct.get('t_first_s'))} {fmt(ct.get('t_opt_s'))} "
                  f"{fmt(ct.get('t_motion_s'))} {fmt(ct.get('t_total_s'))}")
        for var in ("curobo", "ourplanner"):
            rr = [r for r in rows if r.get("variant") == var]
            if rr:
                t = policy.rescore_rows(rr)["total"]
                print(f"  cuTAMP {var}: success {t['success_band']}/{len(rr)}, "
                      f"placed {t['placed']}/{t['n']}, in-band {t['ok_band']}/{t['n']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("export", "plan", "execute"):
        p = sub.add_parser(name)
        p.add_argument("--setting", choices=["mugs", "full"], required=True)
        p.add_argument("--seeds", default="0-4")
        if name == "plan":
            p.add_argument("--particles", type=int, default=1024)
            p.add_argument("--opt-steps", type=int, default=1000)
            p.add_argument("--max-dur", type=float, default=120.0)
            p.add_argument("--initial-plans", type=int, default=0)
            p.add_argument("--motion-tries", type=int, default=5)
            p.add_argument("--plan-dir", default="")
        if name == "execute":
            p.add_argument("--variants", default="curobo,ourplanner")
            p.add_argument("--record", action="store_true")
            p.add_argument("--plan-dir", default="")
            p.add_argument("--suffix", default="")
    p = sub.add_parser("report")
    p.add_argument("--suffix", default="")
    args = ap.parse_args()
    {"export": cmd_export, "plan": cmd_plan, "execute": cmd_execute, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
