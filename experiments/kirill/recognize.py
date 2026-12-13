"""Compare camera recognition and simulator observations in Junxuan's pickup scene."""
import argparse
from contextlib import ExitStack
import math
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dish_arrange import DishArrangeEnv
import dish_arrange.grasp as grasp
from dish_arrange.grasp.camera_capture import recognize_scene
from dish_arrange.scene import ObjectSpec
from dish_arrange.utensils import CATALOG, designs, utensil_spec
from scripts.demo_facing_down import demo_scene, LiveViewer, StateLog
from scripts.lndf_utensils import lift_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--mug-id", help="replace cup_0 with this NDF mug (ID or prefix)")
    parser.add_argument("--bowl-design", help="replace bowl_0 with a named procedural bowl")
    parser.add_argument("--mode", choices=("camera", "simulator", "simulator_recognition"), default="simulator_recognition",
                        help="simulator_recognition uses camera labels with exact simulator cloud and pose")
    parser.add_argument("--lift", action="store_true", help="predict a grasp and test a pickup")
    parser.add_argument("--target", help="choose an object ID for --lift (default: best feasible LNDF score)")
    parser.add_argument("--live", action="store_true", help="show MuJoCo (use mjpython on macOS)")
    parser.add_argument("--speed", type=float, default=1.0, help="live playback speed")
    parser.add_argument("--record", type=Path, help="save a trajectory for scripts/replay.py")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    if args.seeds < 1 or (args.target and not args.lift):
        parser.error("use a positive --seeds and specify --lift when using --target")

    cfg = demo_scene()
    if args.mug_id:
        cfg.objects[0] = ObjectSpec("mug_0", "ndf_mug", mug_id=args.mug_id)
    if args.bowl_design:
        if args.bowl_design not in designs("bowl"):
            parser.error(f"unknown bowl design; choose from {', '.join(designs('bowl'))}")
        cfg.objects[-1] = utensil_spec("bowl_0", args.bowl_design)
    if args.mug_id or args.bowl_design:
        # The stock spawn region is sized for small cups. Larger meshes need
        # enough clear table for all three footprints and the disjoint gaps.
        cfg.spawn_region = (.22, .70, .10, .54)
    env = DishArrangeEnv(cfg)
    if args.target and args.target not in env.object_ids:
        parser.error(f"available IDs: {', '.join(env.object_ids)}")
    correct = total = 0
    with ExitStack() as stack:
        viewer = stack.enter_context(LiveViewer(env, speed=args.speed)) if args.live else None
        for seed in range(args.seed, args.seed + args.seeds):
            env.reset(seed=seed)
            if viewer:
                viewer.viewer.sync()
            with ExitStack() as recording:
                log = recording.enter_context(StateLog(env)) if args.record else None
                matched = run_scene(env, cfg, seed, args)
            if matched is not None:
                correct += matched
                total += len(cfg.objects)
            if log:
                path = args.record
                if args.seeds > 1:
                    path = path.with_name(f"{path.stem}_seed{seed}.npz")
                log.save(path, cfg, seed, extra={"grasp_mode": args.mode, "correct": matched})
                print(f"Saved {path}", flush=True)
        if total:
            print(f"Recognition: {correct}/{total} expected dishes correctly classified and matched.")
        if viewer:
            print("Close the viewer to finish.", flush=True)
            while viewer.viewer.is_running():
                viewer.viewer.sync()
                time.sleep(.05)


def run_scene(env, cfg, seed, args):
    print(f"Seed {seed}, observation mode={args.mode}", flush=True)
    correct = None
    if args.mode in {"camera", "simulator_recognition"}:
        detections = recognize_scene(env)
        correct = 0
        for spec in cfg.objects:
            detection = detections.get(spec.object_id)
            predicted = detection.category if detection else "missing"
            # Ground truth is read only for this evaluation, after recognition.
            expected = CATALOG[spec.design].category if spec.design else {
                "bowl": "bowl", "simple_cup": "mug", "ndf_mug": "mug",
            }[spec.kind]
            correct += predicted == expected
            print(f"  {spec.object_id}: predicted={predicted}, expected={expected}")
    else:
        print("Using simulator object clouds, exact poses, and asset categories.", flush=True)
    if args.lift:
        options = []
        for oid in ([args.target] if args.target else env.object_ids):
            # The shared entry point selects the requested observation source.
            options.extend(grasp.propose_grasps(env, oid, n=1, mode=args.mode))
        if options:
            best = max(options, key=lambda g: g.score)
            print(f"First pickup: {best.object_id}, grasp={best.name}, score={best.score:.4f}", flush=True)
            held, detail = lift_test(env, best.object_id, best, seed)
            print(f"Lift {'passed' if held else 'failed'}: {detail}")
        else:
            print("No reachable grasp for the requested selection.")
    return correct


if __name__ == "__main__":
    main()
