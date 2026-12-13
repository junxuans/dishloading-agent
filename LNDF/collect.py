#!/usr/bin/env python3
"""Manually choose an open-gripper pose and press Enter to save an LNDF demo.

Run: python3 LNDF/collect.py

The smoke-test table/rack has one NDF mug and a detached Franka Hand. Move it
freely, toggle its query cloud with T, and save with Enter. No IK or pose checks.
"""
from pathlib import Path
from queue import Empty, SimpleQueue
import argparse
import importlib.util
import math
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "demonstrations"
DEFAULT_MUG_ID = "3d1754b7cb46c0ce5c8081810641ef6"
QUERY_SIZE = (0.06, 0.09, 0.06)  # box dimensions in TCP coordinates, meters
QUERY_OFFSET = (0.0, 0.0, -0.01)  # box center relative to TCP
sys.path.insert(0, str(ROOT))

CONTROLS = """Click the scene; hold movement keys for smooth motion.
W / S: world X + / -     A / D: world Y + / -
E / Q: world Z + / -
I / K: local X rotation + / -
J / L: local Y rotation + / -
U / O: local Z rotation + / -
Enter: save    N: new mug pose    H: reset gripper
[ / ]: previous / next mug model
T: show/hide query points    , / .: shrink/grow query box
- / =: smaller / larger movement steps
Mouse: left drag orbit, right drag pan, scroll zoom. Esc: quit.
Gripper stays open. Pose editing has no collision filtering."""


def ensure_runtime(script, interactive=False):
    """Use project dependencies and run the GLFW window on the OS main thread."""
    if any(importlib.util.find_spec(name) is None for name in ("mujoco", "numpy")):
        python = ROOT / ".venv/bin/python"
        if not python.is_file() or Path(sys.executable).absolute() == python:
            raise SystemExit("Install the project dependencies in your Python environment first.")
        os.execv(str(python), [str(python), str(Path(script).resolve()), *sys.argv[1:]])
    if interactive and sys.platform == "darwin" and "MJPYTHON_BIN" in os.environ:
        environ = {k: v for k, v in os.environ.items() if not k.startswith("MJPYTHON_")}
        os.execve(sys.executable, [sys.executable, str(Path(script).resolve()), *sys.argv[1:]], environ)


def make_query_points(size=QUERY_SIZE, offset=QUERY_OFFSET, count=1000):
    import numpy as np
    return ((np.random.default_rng(0).random((count, 3)) - 0.5)
            * size + offset).astype(np.float32)


def create_scene(mug_id, scale=0.3, seed=0, query_points=None):
    """Reuse scene/assets and object APIs; detach the hand in this editor only."""
    import copy
    import xml.etree.ElementTree as ET
    import mujoco
    import numpy as np
    from dish_arrange import DishArrangeEnv, SceneConfig
    from dish_arrange.contracts import GRIPPER_OPEN, mat_to_pose
    from dish_arrange.scene import ROBOT_XML, build_scene_xml

    class FloatingGripperScene(DishArrangeEnv):
        # The inherited object, point-cloud, rendering and pose APIs still apply.
        # Arm control APIs are intentionally unused: this model has no arm.
        def __init__(self):
            self.cfg = SceneConfig.ndf([mug_id], scale=scale)
            self.object_ids = ["mug_0"]
            self.assets = {"mug_0": self.cfg.objects[0].load_asset()}
            root = ET.fromstring(build_scene_xml(self.cfg, self.assets))
            root.remove(root.find("include"))
            robot = ET.parse(ROBOT_XML).getroot()
            for element in robot.find("default"):
                root.find("default").append(copy.deepcopy(element))
            meshes = {"hand_c", "hand_0", "hand_1", "hand_2", "hand_3", "hand_4", "finger_0", "finger_1"}
            for element in robot.find("asset"):
                name = element.get("name", Path(element.get("file", "")).stem)
                if element.tag != "mesh" or name in meshes:
                    root.find("asset").append(copy.deepcopy(element))
            hand = copy.deepcopy(robot.find(".//body[@name='hand']"))
            hand.set("mocap", "true")
            hand.set("childclass", "fr3")
            hand.set("pos", "0 0 0")
            hand.set("quat", "1 0 0 0")
            for name, opening in (("left_finger", GRIPPER_OPEN), ("right_finger", -GRIPPER_OPEN)):
                finger = hand.find(f"body[@name='{name}']")
                finger.remove(finger.find("joint"))
                pos = np.fromstring(finger.get("pos"), sep=" ")
                pos[1] += opening
                finger.set("pos", " ".join(map(str, pos)))
            root.find("worldbody").append(hand)
            self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            self.data = mujoco.MjData(self.model)
            self._obj_jnt = {"mug_0": self.model.joint("mug_0_joint").id}
            self._obj_body = {"mug_0": self.model.body("mug_0").id}
            self._tcp_sid = self.model.site("tcp").id
            self._hand_mocap = self.model.body("hand").mocapid
            self._rack_bid = self.model.body("rack").id
            self.gravity_compensation = False
            self._renderer, self._render_failed, self._render_size = None, False, (480, 640)
            self.query_points = make_query_points() if query_points is None else np.array(query_points, copy=True)
            self.reset(seed=seed)

        def reset(self, seed=0):
            self.rng = np.random.default_rng(seed)
            mujoco.mj_resetData(self.model, self.data)
            self.reset_gripper()
            for oid, (pos, quat) in self.sample_spawn_poses().items():
                self.set_object_pose(oid, pos, quat)
            self.settle(300)

        def set_tcp_pose(self, T):
            hand_pose = T.copy()
            hand_pose[:3, 3] -= T[:3, :3] @ self.model.site("tcp").pos
            pos, quat = mat_to_pose(hand_pose)
            self.data.mocap_pos[self._hand_mocap] = pos
            self.data.mocap_quat[self._hand_mocap] = quat
            mujoco.mj_kinematics(self.model, self.data)

        def reset_gripper(self):
            T = np.diag([1.0, -1.0, -1.0, 1.0])
            T[:3, 3] = [0.4, 0.0, 0.35]
            self.set_tcp_pose(T)

    return FloatingGripperScene()


def move_gripper(env, key, translation_step=0.005, rotation_step=math.radians(5)):
    """Translate/rotate the detached gripper directly; every target is allowed."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    translations = {"W": (0, 1), "S": (0, -1), "A": (1, 1), "D": (1, -1),
                    "E": (2, 1), "Q": (2, -1)}
    rotations = {"I": (0, 1), "K": (0, -1), "J": (1, 1), "L": (1, -1),
                 "U": (2, 1), "O": (2, -1)}
    target = env.T_world_tcp()
    if key in translations:
        axis, sign = translations[key]
        target[axis, 3] += sign * translation_step
    elif key in rotations:
        axis, sign = rotations[key]
        rotvec = np.zeros(3)
        rotvec[axis] = sign * rotation_step
        target[:3, :3] = target[:3, :3] @ Rotation.from_rotvec(rotvec).as_matrix()
    else:
        return None
    env.set_tcp_pose(target)
    return True


class PoseViewer:
    """MuJoCo rendering with our own GLFW input, without Simulate shortcuts.

    Input, editing and rendering all run on one thread. GLFW repeat events are
    ignored: held movement is integrated once per frame and cleared on release.
    """
    def __init__(self, env, key_callback):
        import glfw
        import mujoco
        self.env, self.key_callback = env, key_callback
        self.pressed = {}
        self.last_tick = time.perf_counter()
        self.texts = ("", "")
        self.show_queries = False
        self._query_points, self._query_pose, self._query_base = None, None, -1
        if not glfw.init():
            raise RuntimeError("Could not initialize the graphics window")
        self.window = glfw.create_window(1200, 800, "NDF demonstration editor", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not create the graphics window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.45, 0.05, 0.18]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.9, 145, -25
        self.opt = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(env.model, maxgeom=env.model.ngeom + 11000)
        # Shadow/reflection passes are expensive for thousands of query dots.
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        self.context = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self._cursor = glfw.get_cursor_pos(self.window)
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_window_focus_callback(self.window, self.on_focus)
        glfw.set_cursor_pos_callback(self.window, self.on_mouse)
        glfw.set_mouse_button_callback(self.window, lambda *_: self.reset_cursor())
        glfw.set_scroll_callback(self.window, self.on_scroll)

    def on_key(self, window, key, scancode, action, mods):
        import glfw
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                self.close()
            else:
                if key in map(ord, "WSADEQIKJLUO"):
                    self.pressed[key] = time.perf_counter()
                self.key_callback(key)
        elif action == glfw.RELEASE:
            self.pressed.pop(key, None)

    def on_focus(self, window, focused):
        if not focused:
            self.pressed.clear()

    def reset_cursor(self):
        import glfw
        self._cursor = glfw.get_cursor_pos(self.window)

    def on_mouse(self, window, x, y):
        import glfw
        import mujoco
        dx, dy = x - self._cursor[0], y - self._cursor[1]
        self._cursor = (x, y)
        height = max(1, glfw.get_window_size(window)[1])
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        else:
            return
        mujoco.mjv_moveCamera(self.env.model, action, dx / height, dy / height, self.cam)

    def on_scroll(self, window, xoffset, yoffset):
        import mujoco
        mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0, -0.05 * yoffset, self.cam)

    def poll_events(self):
        import glfw
        glfw.poll_events()

    def repeat_movement(self, step, angle):
        now = time.perf_counter()
        dt = min(0.05, now - self.last_tick)
        self.last_tick = now
        for key, start in tuple(self.pressed.items()):
            if now - start >= 0.05:
                move_gripper(self.env, chr(key), step * 20 * dt, angle * 10 * dt)

    def set_texts(self, texts):
        self.texts = texts[2:]

    def sync(self):
        import glfw
        import mujoco
        import numpy as np
        mujoco.mjv_updateScene(self.env.model, self.env.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if self.show_queries:
            base = self.scene.ngeom
            local = self.env.query_points
            changed = self._query_base != base or not np.array_equal(local, self._query_points)
            if changed:
                size, mat, rgba = np.full(3, 0.0015), np.eye(3).ravel(), np.array([1.0, 0.5, 0.05, 0.8])
                for i in range(len(local)):
                    mujoco.mjv_initGeom(self.scene.geoms[base + i], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        size, np.zeros(3), mat, rgba)
                self._query_points, self._query_pose, self._query_base = local.copy(), None, base
            T = self.env.T_world_tcp()
            if not np.array_equal(T, self._query_pose):
                points = local @ T[:3, :3].T + T[:3, 3]
                for i, point in enumerate(points):
                    self.scene.geoms[base + i].pos[:] = point
                self._query_pose = T.copy()
            self.scene.ngeom = base + len(local)
        else:
            self._query_base = -1
        width, height = glfw.get_framebuffer_size(self.window)
        if width and height:
            viewport = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjr_render(viewport, self.scene, self.context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               viewport, *self.texts, self.context)
            glfw.swap_buffers(self.window)
        else:
            glfw.wait_events_timeout(0.05)

    def is_running(self):
        import glfw
        return not glfw.window_should_close(self.window)

    def close(self):
        import glfw
        glfw.set_window_should_close(self.window, True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        import glfw
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


def save_demonstration(env, output_dir=OUTPUT_DIR):
    """Save the visible pose without assessing it. Poses are xyz + xyzw.

    Five LNDF fields, plus mesh_scale for visualization of the same mug.
    Query points are local to TCP; obj_pcd_ori is local to the mug.
    """
    import numpy as np
    from dish_arrange.contracts import mat_to_pose

    def pose(T):
        p, q = mat_to_pose(T)
        return np.r_[p, q[1:], q[0]]

    oid = env.object_ids[0]
    asset = env.assets[oid]
    fields = dict(obj_pcd_ori=env.get_point_cloud(oid, frame="object"),
                  obj_pose_world=pose(env.T_world_obj(oid)),
                  ee_pose_world=pose(env.T_world_tcp()),
                  gripper_pts_uniform=env.query_points.astype(np.float32),
                  shapenet_id=np.asarray(asset.meta["full_id"]),
                  mesh_scale=np.asarray(asset.meta["scale"]))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        path = output_dir / f"grasp_demo_{asset.meta['full_id']}_{index:03d}.npz"
        try:
            stream = path.open("xb")
            break
        except FileExistsError:
            index += 1
    with stream:
        np.savez_compressed(stream, **fields)
    print(f"Saved {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--mug-id", help="NDF mug ID or unique prefix")
    selection.add_argument("--mug-index", type=int, help="zero-based index from --list-mugs")
    parser.add_argument("--list-mugs", action="store_true", help="list every downloaded mug, then exit")
    parser.add_argument("--scale", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--query-size", type=float, nargs=3, default=QUERY_SIZE, metavar=("X", "Y", "Z"))
    parser.add_argument("--query-offset", type=float, nargs=3, default=QUERY_OFFSET, metavar=("X", "Y", "Z"))
    parser.add_argument("--query-count", type=int, default=1000)
    args = parser.parse_args()
    if not math.isfinite(args.scale) or args.scale <= 0 or args.seed < 0:
        parser.error("scale must be positive and finite; seed must be nonnegative")
    if (not all(math.isfinite(x) and x > 0 for x in args.query_size)
            or not all(math.isfinite(x) for x in args.query_offset)
            or not 1 <= args.query_count <= 10000):
        parser.error("query size must be positive, offset finite, and count between 1 and 10000")
    from dish_arrange.assets import DEFAULT_MUGS, list_ndf_mugs
    mugs = list_ndf_mugs()
    if not mugs:
        parser.error("No NDF mugs found; run bash scripts/fetch_assets.sh")
    if args.list_mugs:
        for index, mug in enumerate(mugs):
            label = " (curated default)" if any(mug.startswith(p) for p in DEFAULT_MUGS) else ""
            print(f"{index:3d}  {mug}{label}")
        return
    if args.mug_index is not None:
        if not 0 <= args.mug_index < len(mugs):
            parser.error(f"mug-index must be between 0 and {len(mugs) - 1}")
        index = args.mug_index
    else:
        matches = [i for i, mug in enumerate(mugs) if mug.startswith(args.mug_id or DEFAULT_MUG_ID)]
        if len(matches) != 1:
            parser.error("mug-id must match exactly one ID from --list-mugs")
        index = matches[0]
    ensure_runtime(__file__, interactive=True)
    import numpy as np

    queries = make_query_points(args.query_size, args.query_offset, args.query_count)
    step, angle = 0.005, math.radians(5)
    show_queries = False
    direction, failed = 0, 0
    print(CONTROLS, flush=True)
    while True:
        print(f"Loading mug [{index}/{len(mugs) - 1}] {mugs[index]}...", flush=True)
        try:
            env = create_scene(mugs[index], args.scale, args.seed, queries)
        except ImportError as error:
            parser.exit(1, f"Missing mesh-processing dependency: {error}\n"
                           f"Install project dependencies with: {sys.executable} -m pip install -e {ROOT}\n")
        except (ValueError, RuntimeError, IndexError, FileNotFoundError) as error:
            if not direction or failed >= len(mugs) - 1:
                parser.exit(1, f"Could not load mug: {error}\n")
            print(f"Could not prepare this mesh: {error}; trying the next model.", flush=True)
            failed += 1
            index = (index + direction) % len(mugs)
            continue
        failed = 0
        keys = SimpleQueue()
        switch = 0
        status = "Choose a pose; Enter saves it."
        with PoseViewer(env, keys.put) as viewer:
            while viewer.is_running() and not switch:
                viewer.poll_events()
                try:
                    while True:
                        code = keys.get_nowait()
                        key = chr(code) if 0 <= code < 128 else ""
                        if code in (257, 335):
                            status = f"Saved {save_demonstration(env, args.output_dir).name}"
                        elif key in ("[", "]"):
                            switch = -1 if key == "[" else 1
                            break
                        elif key == "T":
                            show_queries = not show_queries
                        elif key in (",", "."):
                            offset = np.asarray(args.query_offset)
                            env.query_points = (offset + (env.query_points - offset)
                                                * (0.9 if key == "," else 1.1)).astype(np.float32)
                        elif key == "N":
                            args.seed += 1
                            env.reset(seed=args.seed)
                            status = f"New mug pose (seed {args.seed})."
                        elif key == "H":
                            env.reset_gripper()
                            status = "Gripper reset."
                        elif key in ("-", "="):
                            factor = 0.5 if key == "-" else 2
                            step = min(0.04, max(0.00025, step * factor))
                            angle = min(math.radians(20), max(math.radians(0.25), angle * factor))
                        elif move_gripper(env, key, step, angle):
                            status = "Moved."
                except Empty:
                    pass
                viewer.set_texts((None, None, CONTROLS,
                                  f"Mug {index}/{len(mugs) - 1}: {mugs[index]}\n"
                                  f"Step: {step * 1000:g} mm / {math.degrees(angle):g} deg\n{status}"))
                viewer.repeat_movement(step, angle)
                viewer.show_queries = show_queries
                viewer.sync()
        if not switch:
            break
        queries = env.query_points.copy()
        direction = switch
        index = (index + switch) % len(mugs)


if __name__ == "__main__":
    ensure_runtime(__file__)
    main()
