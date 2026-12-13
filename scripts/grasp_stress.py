#!/usr/bin/env python3
"""Where does the classical rim heuristic break, and does LNDF hold up there?

Single-dish pick tests on TEST designs, depth perception, per condition:

  upright   control: dish alone, upright, two cameras, 1.5 mm noise
  one_cam   only the 'front' camera (half the rim unseen)
  noisy     4 mm depth noise
  leaning   cup / mug / small bowl dropped into a large bowl: it rests tilted 25-40 deg
  stacked   cup / mug / small bowl standing on a plate (raised, the plate rim around it)
  crowded   three other dishes within 1-2 cm around it (occlusion, cluttered segmentation)
  shapenet  real ShapeNet mug meshes (NDF set): irregular rims, thick walls, varied handles
  lying     cup / mug knocked over onto its side (the rim faces sideways, not up)
  propped   plate / bowl leaning 15-65 deg against the outside of a large bowl
  noisy6    6 mm depth noise (wider than the heuristic's 5 mm rim band)

Methods: ``heuristic``, ``lndf`` (normalized rim-pinch LNDF with the refinement in
``lndf_grasps``) and ``lndf_plain`` (the same LNDF without it) see the depth cameras of each
condition; Kirill's manual-demo LNDF runs as ``manual`` (the simulator's object cloud, so camera
conditions do not apply) and ``manual_camera`` (his RGB-D perception: one upright mug or bowl,
so only ``upright`` and ``shapenet``). Both cover mugs and bowls only.

For each method the candidates are tried best first (state restored between tries): plan the pick
(approach, grasp, lift, a short move up; no place, so the test measures the grasp alone), skip
candidates the planner rejects, execute up to 3; a trial succeeds when the dish ends between both
fingers 4 cm above where it started.

    python scripts/grasp_stress.py run --method heuristic --cond leaning
    python scripts/grasp_stress.py run --method lndf --cond all
    python scripts/grasp_stress.py run --method manual --cond all
    python scripts/grasp_stress.py report
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dish_arrange.contracts import euler_xyz_to_quat, quat_mul  # noqa: E402
from dish_arrange.env import DishArrangeEnv  # noqa: E402
from dish_arrange.grasp import lndf as LN  # noqa: E402
from dish_arrange.grasp import propose_grasps  # noqa: E402
from dish_arrange.planning.fallback import tilt_deg  # noqa: E402
from dish_arrange.rack import RackConfig  # noqa: E402
from dish_arrange.scene import ObjectSpec, SceneConfig  # noqa: E402
from dish_arrange.utensils import TEST, classify_grasp, utensil_spec  # noqa: E402

OUT = ROOT / "outputs/grasp_stress"
CONDS = ("upright", "one_cam", "noisy", "leaning", "stacked", "crowded", "shapenet",
         "lying", "propped", "noisy6")
PROPPED = [d for d in TEST if d.startswith(("plate", "bowl")) and d != "bowl_large_test"]
SMALLISH = [d for d in TEST if d.startswith(("cup", "mug")) or d == "bowl_small_test"]
NEIGHBOURS = ("plate_side_test", "bowl_conical_test", "cup_round_test", "mug_belly_test")
RACK = RackConfig(pos=(0.50, -0.40, 0.0))
TRIES = 3
METHODS = ("heuristic", "lndf_plain", "lndf", "manual", "manual_camera")
MANUAL_CONDS = {"manual": ("upright", "leaning", "stacked", "crowded", "shapenet"),
                "manual_camera": ("upright", "shapenet")}


def mug_or_bowl(design):
    return design.startswith(("mug", "bowl")) or not design.endswith("_test")   # ShapeNet ids are mugs


def designs_for(cond, method="heuristic"):
    if cond in ("leaning", "stacked"):
        out = SMALLISH
    elif cond == "lying":
        out = [d for d in SMALLISH if not d.startswith("bowl")]
    elif cond == "propped":
        out = PROPPED
    elif cond == "shapenet":
        from dish_arrange.assets import list_ndf_mugs
        out = [m[:8] for m in list_ndf_mugs()]          # every fetched ShapeNet mug
    else:
        out = list(TEST)
    if method.startswith("manual"):
        out = [d for d in out if mug_or_bowl(d)] if cond in MANUAL_CONDS[method] else []
    return out


def spec_radius(spec):
    from dish_arrange.utensils import CATALOG
    d = CATALOG[spec.design]
    return max(d.top_radius, d.bottom_radius)


def build(cond, design, k):
    """Env with the target dish ``dish`` posed for condition ``cond``; pose variant ``k``."""
    rng = np.random.default_rng(1000 * k + zlib.crc32(f"{cond}/{design}".encode()) % 997)
    c = np.array([rng.uniform(0.44, 0.56), rng.uniform(0.10, 0.30), 0.0])
    yaw = float(rng.uniform(-np.pi, np.pi))
    if cond == "shapenet":
        spec = ObjectSpec("dish", "ndf_mug", mug_id=design)
    else:
        spec = utensil_spec("dish", design)
    objs, poses = [spec], {"dish": (c, euler_xyz_to_quat(0, 0, yaw))}
    if cond in ("leaning", "stacked"):
        host = "bowl_large_test" if cond == "leaning" else "plate_coupe_test"
        objs.append(utensil_spec("host", host))
        poses["host"] = (c, euler_xyz_to_quat(0, 0, 0))
        if cond == "leaning":
            ang = float(rng.uniform(-np.pi, np.pi))
            off = 0.015 * np.array([np.cos(ang), np.sin(ang), 0.0])
            axis = np.array([-np.sin(ang), np.cos(ang), 0.0])          # tilt the top toward the offset
            tilt = np.r_[np.cos(0.225), np.sin(0.225) * axis]
            poses["dish"] = (c + off + [0, 0, 0.03], quat_mul(tilt, euler_xyz_to_quat(0, 0, yaw)))
        else:
            poses["dish"] = (c + [0, 0, 0.012], euler_xyz_to_quat(0, 0, yaw))
    if cond == "lying":
        # Knocked over: on its side, rim facing a random horizontal direction.
        r = float(spec_radius(spec))
        side = quat_mul(euler_xyz_to_quat(0, 0, yaw), euler_xyz_to_quat(np.pi / 2, 0, 0))
        poses["dish"] = (c + [0, 0, r + 0.004], side)
    if cond == "propped":
        # Leaning 50 deg against the outside of a large bowl: lower edge on the table at distance D
        # from the host's centre, resting on the host's rim (radius Rh, height Hh).
        from dish_arrange.utensils import CATALOG
        host = CATALOG["bowl_large_test"]
        objs.append(utensil_spec("host", "bowl_large_test"))
        poses["host"] = (c, euler_xyz_to_quat(0, 0, 0))
        r, h = spec_radius(spec), CATALOG[design].height
        Rh, Hh, th = host.top_radius, host.height, np.radians(50)
        D = Rh + Hh / np.tan(th) + 0.01
        ang = float(rng.uniform(-np.pi, np.pi))
        out = np.array([np.cos(ang), np.sin(ang), 0.0])
        axis = np.array([-np.sin(ang), np.cos(ang), 0.0])
        q_tilt = np.r_[np.cos(th / 2), np.sin(th / 2) * axis]       # dish axis leans away from the host
        up = np.array([np.cos(ang) * np.sin(th), np.sin(ang) * np.sin(th), np.cos(th)])
        centre = c + out * (D - r * np.cos(th)) + [0, 0, r * np.sin(th)] + 0.5 * h * up * 0.2
        poses["dish"] = (centre + [0, 0, 0.004], quat_mul(q_tilt, euler_xyz_to_quat(0, 0, yaw)))
    if cond == "crowded":
        r_t = 0.08
        for i, nb in enumerate(rng.choice(NEIGHBOURS, 3, replace=False)):
            ang = float(rng.uniform(0, 2 * np.pi)) if i == 0 else ang + 2 * np.pi / 3 + rng.uniform(-0.3, 0.3)
            objs.append(utensil_spec(f"nb{i}", str(nb)))
            poses[f"nb{i}"] = (c + (r_t + 0.03) * np.array([np.cos(ang), np.sin(ang), 0.0]) * 1.15,
                               euler_xyz_to_quat(0, 0, float(rng.uniform(-np.pi, np.pi))))
    env = DishArrangeEnv(SceneConfig(objects=objs, rack=RACK, name=f"stress_{cond}"), seed=k)
    env.reset(seed=k, randomize=False, settle_steps=10, object_poses=poses)
    env.settle(800 if cond in ("leaning", "lying", "propped") else 200)
    return env


def pick_test(env, oid, grasp, seed=0):
    """Plan approach, grasp, lift (straight up, or out along the axis of a tilted dish) and a short
    move up; execute to the lift; success = the dish is between both fingers 4 cm above its start."""
    from dish_arrange.contracts import HOME_Q
    from dish_arrange.planning.fallback import follow, held
    from dish_arrange.planning.pick_place import ik_to_tcp, lift_pose, plan_pick

    T_here = env.T_world_obj(oid).copy()
    T_up = lift_pose(env, oid, grasp.tcp_in_world(T_here))
    T_up[2, 3] += 0.08
    q_up, ok, _, _ = ik_to_tcp(env, T_up, HOME_Q)
    if not ok:
        return False, "plan carry: IK"
    res = plan_pick(env, grasp, q_up, seed=seed)
    if not res.ok:
        return False, f"plan {res.phase}: {res.reason}"
    k = int(res.extra["held_check"])
    follow(env, res.joint_traj[:k], res.gripper_cmds[:k], oid, {}, open_w=grasp.width)
    return held(env, oid, float(T_here[2, 3])), f"z={env.get_object_pose(oid)[0][2]:.3f}"


def try_grasps(env, grasps):
    """Coordinator order: candidates the planner rejects (IK / collision on the way down) are
    skipped at no cost; up to ``TRIES`` plannable ones are executed, best first."""
    state = env.get_state()
    trials = []
    executed = 0
    for g in grasps:
        if executed >= TRIES:
            break
        env.set_state(state)
        with contextlib.redirect_stdout(io.StringIO()):
            ok, info = pick_test(env, "dish", g)
        planned = not info.startswith("plan ")
        executed += planned
        trials.append(dict(grasp=g.name, ok=bool(ok), planned=planned, info=info,
                           label=classify_grasp(env.assets["dish"], g.T_obj_tcp)
                           if "category" in env.assets["dish"].meta else None))
        if ok:
            break
    env.set_state(state)
    return trials


def cmd_run(args):
    conds = CONDS if args.cond == "all" else (args.cond,)
    OUT.mkdir(parents=True, exist_ok=True)
    for cond in conds:
        path = OUT / f"{args.method}__{cond}.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        done = {(r["cond"], r["design"], r["pose"]) for r in rows if "error" not in r}
        rows = [r for r in rows if "error" not in r]
        cams = ("front",) if cond == "one_cam" else ("front", "side")
        LN.set_observation("depth", cameras=cams,
                           noise={"noisy": 0.004, "noisy6": 0.006}.get(cond, 0.0015))
        designs = designs_for(cond, args.method)
        if not designs:
            continue
        for design in designs:
            for k in range(args.poses):
                if (cond, design, k) in done:
                    continue
                try:
                    env = build(cond, design, k)
                    t0 = time.perf_counter()
                    with contextlib.redirect_stdout(io.StringIO()):
                        if args.method == "lndf_plain":       # before the refinement (lndf.IMPROVED)
                            gs = LN.lndf_grasps(env, "dish", n=6, improved=False)
                        else:
                            gs = propose_grasps(env, "dish", n=6, method=args.method)
                    gen_s = time.perf_counter() - t0
                    trials = try_grasps(env, gs)
                except Exception as e:  # noqa: BLE001
                    rows.append(dict(cond=cond, design=design, pose=k, error=f"{type(e).__name__}: {e}"))
                    print(f"{cond} {design} {k}: ERROR {e}", flush=True)
                    path.write_text(json.dumps(rows, indent=1))
                    continue
                row = dict(cond=cond, design=design, pose=k, tilt=round(tilt_deg(env, "dish"), 1),
                           n_grasps=len(gs), gen_s=round(gen_s, 1), trials=trials,
                           first_ok=next((t["ok"] for t in trials if t["planned"]), False),
                           any_ok=any(t["ok"] for t in trials),
                           plan_rejects=sum(1 for t in trials if not t["planned"]),
                           no_plannable=not any(t["planned"] for t in trials))
                rows.append(row)
                path.write_text(json.dumps(rows, indent=1))
                print(f"{args.method} {cond:8s} {design:22s} pose {k}: tilt {row['tilt']:4.0f}  "
                      f"first={'ok' if row['first_ok'] else 'FAIL'} any={'ok' if row['any_ok'] else 'FAIL'} "
                      f"({[(t['label'], 'ok' if t['ok'] else 'fail' if t['planned'] else 'noplan') for t in trials]})", flush=True)


def _cell(rows):
    return f"{sum(r['first_ok'] for r in rows)}/{len(rows)} / {sum(r['any_ok'] for r in rows)}/{len(rows)}"


def cmd_report(args):
    data = {}
    for p in sorted(OUT.glob("*__*.json")):
        data.setdefault(p.stem.split("__")[0], []).extend(json.loads(p.read_text()))
    methods = [m for m in METHODS if m in data]
    ok = {m: [r for r in data[m] if "error" not in r] for m in methods}
    head = ["| condition | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    lines = ["# Grasp stress test: rim heuristic vs LNDF vs manual-demo LNDF (pick-and-lift)", "",
             f"Cell: first executed grasp lifted / lifted within {TRIES} executions, over dishes x poses. "
             "Candidates the planner rejects are skipped (as in the coordinator) and do not count. "
             "`heuristic` and `lndf` see the condition's depth cameras; `manual` (Kirill's manual-demo "
             "LNDF) gets the simulator's object cloud; `manual_camera` uses Kirill's RGB-D perception "
             "(single upright dish). The manual methods cover mugs and bowls only.", "",
             "## All trials each method ran", ""] + head
    for cond in CONDS:
        cells = []
        for m in methods:
            rr = [r for r in ok[m] if r["cond"] == cond]
            err = sum(1 for r in data[m] if r["cond"] == cond and "error" in r)
            cells.append(_cell(rr) + (f" ({err} err)" if err else "") if rr or err else "-")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    lines += ["", "## Mugs and bowls only, same trials for every method that ran the condition", ""] + head
    for cond in CONDS:
        ran = [m for m in methods if any(r["cond"] == cond for r in ok[m])]
        keys = None
        for m in ran:
            k = {(r["design"], r["pose"]) for r in ok[m] if r["cond"] == cond and mug_or_bowl(r["design"])}
            keys = k if keys is None else keys & k
        cells = []
        for m in methods:
            rr = [r for r in ok[m] if r["cond"] == cond and (r["design"], r["pose"]) in (keys or ())]
            cells.append(_cell(rr) if m in ran and rr else "-")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    lines += ["", "Grasp generation time (s, mean): " + ", ".join(
        f"{m} {np.mean([r['gen_s'] for r in ok[m]]):.1f}" for m in methods if ok[m]), "",
        "Failures by design (first executed grasp; 'none' = no plannable candidate):", ""]
    for m in methods:
        bad = {}
        for r in ok[m]:
            if not r["first_ok"]:
                bad.setdefault(r["cond"], []).append(r["design"].replace("_test", "")
                                                     + (" (none)" if r.get("no_plannable") else ""))
        for cond, ds in bad.items():
            lines.append(f"* {m} / {cond}: " + ", ".join(sorted(ds)))
    errs = [(m, r) for m in methods for r in data[m] if "error" in r]
    if errs:
        lines += ["", "Errors:", ""] + [f"* {m} / {r['cond']} / {r['design']} #{r['pose']}: {r['error'][:160]}"
                                        for m, r in errs]
    text = "\n".join(lines)
    (OUT / "report.md").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--method", choices=METHODS, required=True)
    r.add_argument("--cond", choices=CONDS + ("all",), default="all")
    r.add_argument("--poses", type=int, default=3)
    sub.add_parser("report")
    args = p.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
