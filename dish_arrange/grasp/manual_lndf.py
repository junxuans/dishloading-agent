"""Adapt the manual LNDF worker to the shared object-frame Grasp contract."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import warnings
from weakref import WeakKeyDictionary

import numpy as np

from ..contracts import GRIPPER_OPEN, Grasp, mat_to_pose
from ..ik import solve_ik
from ..utensils import pre_grasp_width
from .lndf import LNDF_DIR, LNDF_PYTHON, ROOT, WEIGHTS

DEMO_DIR = ROOT / "LNDF/demonstrations"
BOWL_DEMO_DIR = ROOT / "outputs/lndf_utensils/physical_demos/bowl"
# Arrangement and planning can ask repeatedly for the same object observation.
# Cache network output only; repeat arm/contact checks against the current scene.
_predictions = WeakKeyDictionary()


def observe(env, object_id, mode, category):
    """Return the local cloud, observed world pose, and chosen demonstration category."""
    if mode == "simulator":
        return env.get_point_cloud(object_id, frame="object"), env.T_world_obj(object_id), category

    from .camera_capture import recognize_scene

    detection = recognize_scene(env).get(object_id)
    if detection is None or detection.category not in {"mug", "bowl"}:
        raise ValueError("no uniquely recognized upright mug or bowl")
    if category is not None and detection.category != category:
        raise ValueError(f"requested {category}, observed {detection.category}")
    if mode == "simulator_recognition":
        return (env.get_point_cloud(object_id, frame="object"),
                env.T_world_obj(object_id), detection.category)
    if detection.pose is None:
        raise ValueError("recognized object has no usable camera pose")
    pose = detection.pose
    local = (detection.points - pose[:3, 3]) @ pose[:3, :3]
    return local, pose, detection.category


def predict_world_grasps(env, object_id, points, T_world_frame, *, category, starts, iterations,
                         queries, demo_initialization, known_shape=True):
    """Run the same normalized manual job as run_grasp.py in its PyTorch env."""
    demo_dir = BOWL_DEMO_DIR if category == "bowl" else DEMO_DIR
    demos = sorted(demo_dir.glob("grasp_demo_*.npz"))
    if not demos:
        hint = (" Run scripts/lndf_utensils.py demos --category bowl --format physical."
                if category == "bowl" else "")
        raise RuntimeError(f"Manual LNDF needs {category} demonstration files in {demo_dir}.{hint}")
    worker = LNDF_DIR / "predict_batch.py"
    worker_inputs = (LNDF_PYTHON, WEIGHTS, worker, LNDF_DIR / "manual_predict.py")
    for required in worker_inputs:
        if not required.is_file():
            raise RuntimeError(f"Manual LNDF needs {required}. See LNDF/README.md.")
    # The manual worker prioritizes same-mesh demonstrations when given an ID.
    # Recognition supplies only the category, so camera inference uses an anonymous target.
    shape_id = "unidentified"
    if known_shape:
        asset = env.assets[object_id]
        shape_id = asset.meta.get("full_id") or asset.meta.get("design") or asset.name
    settings = dict(manual=True, normalize=True, demo_initialization=demo_initialization,
                    demos=[str(path) for path in demos], starts=starts, iterations=iterations,
                    queries=queries, seed=0)
    if not known_shape and category == "mug":
        settings.update(demo_translation_limit_m=.02, demo_rotation_limit_deg=30)
    digest = hashlib.sha256(np.ascontiguousarray(points, dtype=np.float64).tobytes())
    digest.update(np.asarray(T_world_frame, dtype=np.float64).tobytes())
    timestamps = [path.stat().st_mtime_ns for path in (*demos, *worker_inputs)]
    digest.update(json.dumps([shape_id, settings, timestamps]).encode())
    key = digest.digest()
    cache = _predictions.setdefault(env, {})
    previous = cache.get(object_id)
    if previous is not None and previous[0] == key:
        return previous[1:]

    print(f"LNDF {object_id}: category={category}, {len(demos)} reference demos from {demo_dir}",
          flush=True)
    pos, quat = mat_to_pose(T_world_frame)
    with TemporaryDirectory(prefix="dish_arrange_lndf_") as directory:
        temp = Path(directory)
        target = temp / "target.npz"
        output = temp / "predictions.npz"
        np.savez_compressed(target, obj_pcd_ori=points, obj_pose_world=np.r_[pos, quat[1:], quat[0]],
                            shapenet_id=np.asarray(shape_id))
        job = dict(settings, target=str(target), output=str(output))
        spec = temp / "job.json"
        spec.write_text(json.dumps(dict(weights=str(WEIGHTS), threads=4, jobs=[job])))
        result = subprocess.run([str(LNDF_PYTHON), str(worker), str(spec)], capture_output=True,
                                text=True, env=dict(os.environ, MPLCONFIGDIR=str(temp / "matplotlib")))
        if result.returncode:
            raise RuntimeError(f"Manual LNDF worker failed:\n{result.stdout[-1500:]}\n{result.stderr[-4000:]}")
        with np.load(output, allow_pickle=False) as data:
            transforms, losses = data["candidates"], data["losses"]
    cache[object_id] = key, transforms, losses
    return transforms, losses


def pickup_reachable(env, object_id, target, q_start, width):
    """Screen two open-hand endpoint configurations in the actual sim scene."""
    # Match the planner's pickup endpoints, including the tilted-rim backoff.
    from ..planning.pick_place import APPROACH_Z

    approach = target.copy()
    approach[2, 3] += APPROACH_Z
    if -0.97 < target[2, 2] < -0.5:
        approach[:3, 3] = target[:3, 3] - APPROACH_Z * target[:3, 2] / -target[2, 2]

    for pose, allow_target_fingers in ((target, True), (approach, False)):
        q, ok, _, _ = solve_ik(env.model, env.data, pose[:3, 3], target_mat=pose[:3, :3],
                               q0=q_start, max_iters=300, n_restarts=20)
        if not ok:
            return False
        env.set_arm_q(q)
        env.set_gripper(width)
        tol = env.contact_threshold()
        if any(contact["dist"] <= tol for contact in
               env.forbidden_contacts(strict=not allow_target_fingers)):
            return False
        if allow_target_fingers and any(
            contact["dist"] <= tol and contact["kind"] == ("finger", "object")
            and object_id not in (contact["body1"], contact["body2"])
            for contact in env.get_contacts()
        ):
            return False
        q_start = q
    return True


def propose_manual_grasps(env, object_id, n, *, category, mode, starts, iterations, queries,
                          demo_initialization):
    try:
        points, T_world_frame, category = observe(env, object_id, mode, category)
    except ValueError as error:
        if mode not in {"camera", "simulator_recognition"}:
            raise
        warnings.warn(f"Camera grasp observation failed for {object_id}: {error}", stacklevel=2)
        return []
    transforms, losses = predict_world_grasps(
        env, object_id, points, T_world_frame, category=category, starts=starts, iterations=iterations,
        queries=queries, demo_initialization=demo_initialization, known_shape=(mode != "camera"),
    )

    # The existing simulated planner multiplies by the actual object pose when
    # reconstructing a pickup target. Express the predicted WORLD target in that
    # frame so its world coordinates, including any perception error, are preserved.
    T_obj_world = np.linalg.inv(T_world_frame if mode != "camera" else env.T_world_obj(object_id))
    state, q_start = env.get_state(), env.arm_q
    width = pre_grasp_width(env.assets[object_id]) if category == "bowl" else GRIPPER_OPEN
    grasps = []
    try:
        for i in np.argsort(losses, kind="stable"):
            target = transforms[i]
            if not np.isfinite(losses[i]) or not np.isfinite(target).all():
                continue
            if mode == "camera":
                world_points = points @ T_world_frame[:3, :3].T + T_world_frame[:3, 3]
                in_hand = (world_points - target[:3, 3]) @ target[:3, :3]
                # Require observed material between the pads at the TCP. Empty
                # space can have a low descriptor loss and still have valid IK.
                between = ((np.abs(in_hand[:, 0]) < .012)
                           & (np.abs(in_hand[:, 2]) < .012)
                           & (np.abs(in_hand[:, 1]) < width))
                if np.count_nonzero(between) < 5:
                    continue
            if not pickup_reachable(env, object_id, target, q_start, width):
                continue
            T_obj_tcp = T_obj_world @ target
            grasps.append(Grasp(object_id, T_obj_tcp, width=width,
                                approach_dir_obj=T_obj_tcp[:3, 2].copy(), score=-float(losses[i]),
                                name=f"lndf_{mode}_s{i}"))
            if len(grasps) == n:
                break
    finally:
        env.set_state(state)
    return grasps
