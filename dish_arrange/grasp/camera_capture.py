"""Sensor adapter. Only RGB-D images and fixed camera calibration cross to perception."""
import copy
from weakref import WeakKeyDictionary
import numpy as np
from dish_arrange import DishArrangeEnv


def capture_frames(env, cameras, noise_std=0.001, seed=0, *, include_rgb=True):
    # Empty-room reference is obtainable before placing an object. It is not a
    # simulator segmentation mask. Robot proprioception keeps reference arm fixed.
    cfg = copy.deepcopy(env.cfg)
    cfg.objects = []
    background = DishArrangeEnv(cfg, render_size=env._render_size)
    background.set_arm_q(env.arm_q)
    background.set_gripper(env.gripper_width)
    import mujoco
    mujoco.mj_forward(background.model, background.data)
    rng = np.random.default_rng(seed)
    frames = {}
    existing_renderer = env._renderer
    try:
        for name in cameras:
            rgb = env.render(name) if include_rgb else None
            depth = env.render(name, depth=True)
            bg = background.render(name, depth=True)
            if depth is None or bg is None or (include_rgb and rgb is None):
                raise RuntimeError('RGB-D rendering unavailable. Run with the main .venv Python on your Mac desktop.')
            H,W = depth.shape
            camera = env.model.camera(name)
            # These are fixed calibrated room-camera poses, not object poses.
            if int(env.model.cam_bodyid[camera.id]) != 0:
                raise ValueError('This adapter currently requires fixed room cameras')
            f = .5 * H / np.tan(np.radians(env.model.cam_fovy[camera.id])/2)
            K = np.array([[f,0,(W-1)/2],[0,f,(H-1)/2],[0,0,1.]])
            T = np.eye(4)
            T[:3,:3] = env.data.cam_xmat[camera.id].reshape(3,3)
            T[:3,3] = env.data.cam_xpos[camera.id]
            measured = depth.astype(float) + rng.normal(0, noise_std, depth.shape)
            frames[name] = dict(rgb=rgb, depth=measured, background_depth=bg, K=K,T_world_camera=T)
    finally:
        if background._renderer is not None:
            background._renderer.close()
        if existing_renderer is None and env._renderer is not None:
            env._renderer.close()
            env._renderer = None
    return frames


# Reuse one observation when the coordinator queries multiple IDs at the same
# configuration. The camera rig, intrinsics and empty-room reference are fixed.
_last_observation = WeakKeyDictionary()


def recognize_scene(env):
    """Classify depth clusters, then associate them with simulator IDs for the planner."""
    from .camera_perception import reconstruct
    from .recognition import recognize_points

    snapshot = env.data.qpos.tobytes()
    previous = _last_observation.get(env)
    if previous is not None and snapshot == previous[0]:
        return previous[1]
    frames = capture_frames(env, ("front", "side", "top", "rack_cam"), include_rgb=False)
    points, _, _ = reconstruct(frames, allow_empty=True)
    detections = recognize_points(points)

    # ID association is a simulator adapter only. Class, cloud, and estimated
    # pose have already been computed before accessing the known body positions.
    objects = list(env.object_ids)
    positions = np.array([env.get_object_pose(oid)[0][:2] for oid in objects]).reshape(-1, 2)
    matched = {}
    for i, detection in enumerate(detections):
        xy = detection.points[:, :2]
        # Reject a component that covers two simulator objects, or a fragmented
        # observation in which two fitted centers could refer to the same ID.
        inside = np.all((positions >= xy.min(0) - .01) & (positions <= xy.max(0) + .01), axis=1)
        indices = np.flatnonzero(inside)
        name = f"unmatched cluster {i + 1}"
        if len(indices) == 1:
            j = indices[0]
            nearby = [d for d in detections if np.linalg.norm(d.center_xy - positions[j]) < .035]
            if len(nearby) == 1 and nearby[0] is detection:
                name = objects[j]
                matched[name] = detection
        x, y = detection.center_xy
        print(f"Recognition {name} -> {detection.category} at ({x:.3f}, {y:.3f}) m, "
              f"{detection.evidence}", flush=True)
    for oid in objects:
        if oid not in matched:
            print(f"Recognition {oid} -> no unique detection", flush=True)
    _last_observation[env] = (snapshot, matched)
    return matched
