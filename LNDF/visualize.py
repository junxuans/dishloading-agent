#!/usr/bin/env python3
"""Restore a saved physical-coordinate mug or bowl grasp on the full FR3.

Run: python3 LNDF/visualize.py [path/to/grasp_demo.npz]
Starts paused at the IK configuration. C closes, O opens, Space pauses/resumes,
R restores the saved scene, and T toggles query points. Hold movement keys to
lift/translate/rotate the hand using local IK and physical joint servos.
"""
from pathlib import Path
import argparse
from queue import Empty, SimpleQueue
import time

from collect import OUTPUT_DIR, ROOT, PoseViewer, ensure_runtime

# Edit this filename to choose a demo when running this file directly.
# Bare filenames are looked up in both datasets. Paths are relative to the repo root.
# Set to None to show the newest demo. A command-line path overrides this setting.
DEMONSTRATION = "grasp_demo_1a97f3c83016abca21d0de04f408950f_005.npz"
BOWL_DEMO_DIR = ROOT / "outputs/lndf_utensils/physical_demos/bowl"
MOVE_SPEED = 0.04  # meters/second
ROTATE_SPEED = 0.25  # radians/second
GRIPPER_SPEED = 0.05  # meters/second per finger; full command ramp takes 0.04 / speed seconds
TRANSLATIONS = {"W": (0, 1), "S": (0, -1), "A": (1, 1), "D": (1, -1),
                "E": (2, 1), "Q": (2, -1)}
ROTATIONS = {"I": (0, 1), "K": (0, -1), "J": (1, 1), "L": (1, -1),
             "U": (2, 1), "Y": (2, -1)}  # O is reserved for opening.
MOVEMENT_KEYS = TRANSLATIONS.keys() | ROTATIONS.keys()

CONTROLS = """Click scene for keyboard focus. Hold keys to move.
C: gradually close gripper and run physics
O: gradually open gripper and run physics
W / S: world X + / -     A / D: world Y + / -
E / Q: world Z + / - (lift / lower)
I / K: local X rotation + / -
J / L: local Y rotation + / -    U / Y: local Z + / -
Movement runs physics; keeps current gripper command.
Space: pause/resume physics
R: restore demonstration (paused, gripper open)
T: show/hide query points
Mouse: left drag orbit, right drag pan, scroll zoom
Esc: quit"""


def select_demo(path=None):
    """CLI paths use cwd; in-code paths use the repo root or dataset folders."""
    if path is not None:
        return Path(path).expanduser().resolve()
    if DEMONSTRATION is not None:
        demo = Path(DEMONSTRATION).expanduser()
        if demo.is_absolute() or demo.parent != Path("."):
            return (ROOT / demo).resolve()
        for directory in (OUTPUT_DIR, BOWL_DEMO_DIR):
            if (directory / demo).is_file():
                return directory / demo
        raise FileNotFoundError(f"No demonstration named {demo} in the mug or bowl dataset")
    files = [path for directory in (OUTPUT_DIR, BOWL_DEMO_DIR) for path in directory.glob("grasp_demo_*.npz")]
    if not files:
        raise FileNotFoundError("No demonstrations found. Run collect.py and press Enter to save one.")
    return max(files, key=lambda path: path.stat().st_mtime_ns)


def restore_demo(path):
    """Rebuild the full robot and solve IK for the saved WORLD-frame TCP pose.

    On IK failure, leave the robot at home and expose the solver residuals.
    Restore the object at its saved pose.
    """
    import numpy as np
    from dish_arrange import DishArrangeEnv, SceneConfig
    from dish_arrange.contracts import GRIPPER_OPEN, pose_to_mat
    from dish_arrange.ik import solve_ik
    from dish_arrange.rack import RackConfig
    from dish_arrange.utensils import CATALOG, pre_grasp_width, utensil_spec

    with np.load(path, allow_pickle=False) as data:
        shape_id, scale = data["shapenet_id"].item(), float(data["mesh_scale"])
        obj_pose, tcp_pose = data["obj_pose_world"].copy(), data["ee_pose_world"].copy()
        query_points = data["gripper_pts_uniform"].copy()
    if shape_id in CATALOG:
        # Match the rack in Soumya's automatic collector.
        rack = RackConfig(n_slots=3, slot_spacing=0.19, pos=(0.50, -0.40, 0.0))
        cfg = SceneConfig(objects=[utensil_spec("dish", shape_id)], rack=rack, name=shape_id)
    else:
        cfg = SceneConfig.ndf([shape_id], scale=scale)
    env = DishArrangeEnv(cfg)
    object_id = env.object_ids[0]
    env.reset(object_poses={object_id: (obj_pose[:3], np.r_[obj_pose[6], obj_pose[3:6]])},
              settle_steps=0)
    env.query_points = query_points
    env.target_tcp = pose_to_mat(tcp_pose[:3], np.r_[tcp_pose[6], tcp_pose[3:6]])
    q, success, pos_error, rot_error = solve_ik(
        env.model, env.data, env.target_tcp[:3, 3], target_mat=env.target_tcp[:3, :3],
        q0=env.arm_q, max_iters=300, n_restarts=20)
    env.ik_result = dict(q=q, success=success, pos_error=pos_error, rot_error=rot_error)
    if success:
        env.set_arm_q(q)
    env.demo_opening = pre_grasp_width(env.assets[object_id]) if shape_id in CATALOG else GRIPPER_OPEN
    env.set_gripper(env.demo_opening)
    env.demo_state = env.get_state()
    reset_motion(env)
    return env


def reset_motion(env):
    env.arm_target = env.arm_q.copy()
    env.hand_target = env.T_world_tcp().copy()
    env.motion_status = ""


def move_hand(env, keys):
    """Update servo targets only; never teleport the robot or attach the mug."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from dish_arrange.ik import solve_ik

    translation, rotation = np.zeros(3), np.zeros(3)
    for key in keys:
        if key in TRANSLATIONS:
            axis, sign = TRANSLATIONS[key]
            translation[axis] += sign
        if key in ROTATIONS:
            axis, sign = ROTATIONS[key]
            rotation[axis] += sign
    if not (translation.any() or rotation.any()):
        return
    # Don't accumulate distant targets if contact prevents the arm from moving.
    if np.max(np.abs(env.arm_target - env.arm_q)) > 0.1:
        env.motion_status = "Waiting for arm to follow (contact or servo lag)."
        return
    target = env.hand_target.copy()
    target[:3, 3] += translation * MOVE_SPEED * env.control_dt
    target[:3, :3] = target[:3, :3] @ Rotation.from_rotvec(
        rotation * ROTATE_SPEED * env.control_dt).as_matrix()
    # A single nearby solve avoids random branch changes and expensive restarts
    # on every movement tick. Keep the previous target if local IK fails.
    q, success, _, _ = solve_ik(
        env.model, env.data, target[:3, 3], target_mat=target[:3, :3],
        q0=env.arm_target, posture_weight=0, max_iters=30, n_restarts=1,
        pos_tol=1e-5, rot_tol=1e-4)
    if not success or np.max(np.abs(q - env.arm_target)) > 1.0 * env.control_dt:
        env.motion_status = "Movement stopped: no nearby IK solution within joint speed limit."
        return
    env.arm_target, env.hand_target = q, target
    env.motion_status = "Moving hand through joint servos."


def step_physics(env, elapsed, pending, gripper, movement=()):
    """Advance physics with a speed-limited gripper opening command.

    Ramp in simulation time so pause/resume and rendering delays cannot cause
    a sudden closure. Reading the current servo command also honors scene reset.
    The final opening target and actuator force limits remain unchanged.
    """
    if not env.ik_result["success"]:
        return 0.0
    pending += min(elapsed, 0.1)
    while pending >= env.control_dt:
        move_hand(env, movement)
        current = float(env.data.ctrl[env.model.actuator("gripper").id])
        delta = GRIPPER_SPEED * env.control_dt
        command = current + max(-delta, min(delta, gripper - current))
        env.step(env.arm_target, command)
        pending -= env.control_dt
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        args.demo = select_demo(args.demo)
    except FileNotFoundError as error:
        parser.error(str(error))
    ensure_runtime(__file__, interactive=True)
    import glfw
    import numpy as np
    from dish_arrange.contracts import GRIPPER_CLOSED

    try:
        env = restore_demo(args.demo)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError, ImportError) as error:
        parser.exit(1, f"Could not restore demonstration: {error}\n")
    print(f"Showing {args.demo}", flush=True)
    result = env.ik_result
    residual = f"position error {result['pos_error'] * 1000:.2f} mm, rotation error {np.degrees(result['rot_error']):.2f} deg"
    if result["success"]:
        ik_status = f"IK solved: {residual}"
        print(f"{ik_status}\nArm joints (rad): {np.round(result['q'], 5)}", flush=True)
    else:
        ik_status = f"IK FAILED: no arm configuration found (20 starts); {residual}"
        print(f"{ik_status}\nRobot stays at home; gripper testing is disabled.", flush=True)
    print(CONTROLS, flush=True)
    keys, show_queries = SimpleQueue(), False
    taps = set()
    running, gripper = False, env.demo_opening
    pending, last_tick = 0.0, time.perf_counter()
    action = "Paused at the saved grasp. Press C to close." if result["success"] else "Saved pose could not be reached by IK."
    with PoseViewer(env, keys.put) as viewer:
        glfw.set_window_title(viewer.window, f"Grasp replay: {args.demo.name}")
        viewer.cam.lookat[:] = [0.3, 0.05, 0.3]
        viewer.cam.distance = 1.3
        while viewer.is_running():
            viewer.poll_events()
            try:
                while True:
                    key = keys.get_nowait()
                    if key == ord("R"):
                        env.set_state(env.demo_state)
                        reset_motion(env)
                        taps.clear()
                        running, gripper, pending = False, env.demo_opening, 0.0
                        action = "Restored saved scene; paused."
                    elif not result["success"]:
                        action = "IK failed; closing and simulation are disabled."
                    elif key == ord("T"):
                        show_queries = not show_queries
                    elif key in (ord("C"), ord("O")):
                        gripper = GRIPPER_CLOSED if key == ord("C") else env.demo_opening
                        running = True
                        action = "Closing gripper." if key == ord("C") else "Opening gripper."
                    elif key == ord(" "):
                        running = not running
                        taps.clear()
                        action = "Physics running." if running else "Physics paused."
                    elif key in map(ord, MOVEMENT_KEYS):
                        taps.add(chr(key))
                        running = True
                        action = "Moving hand; gripper command unchanged."
            except Empty:
                pass
            now = time.perf_counter()
            if not glfw.get_window_attrib(viewer.window, glfw.FOCUSED):
                taps.clear()
                held = set()
            else:
                held = {key for key in MOVEMENT_KEYS
                        if glfw.get_key(viewer.window, ord(key)) == glfw.PRESS}
            if running:
                before = env.data.time
                pending = step_physics(env, now - last_tick, pending, gripper, held | taps)
                if env.data.time > before:
                    taps.clear()
            else:
                pending = 0.0
            last_tick = now
            viewer.set_texts((None, None, CONTROLS,
                              f"Demo: {args.demo.name}\n{ik_status}\n{action}\n{env.motion_status}\n"
                              f"Physics: {'running' if running else 'paused'}\n"
                              f"Gripper target speed: {GRIPPER_SPEED * 1000:g} mm/s per finger\n"
                              f"Jaw opening: {env.gripper_width * 2000:.1f} mm (total)"))
            viewer.show_queries = show_queries
            viewer.sync()


if __name__ == "__main__":
    ensure_runtime(__file__)
    main()
