#!/usr/bin/env python3
"""Week-1 smoke test: the shared setup resets reliably, moves the arm and gripper,
and reports consistent object, grasp, and target poses.

Usage:
  python scripts/smoke_test.py                 # simple procedural cups (fast)
  python scripts/smoke_test.py --ndf           # NDF ShapeNet mugs (needs cached decomposition)
  python scripts/smoke_test.py --render out/   # also save camera images (needs MUJOCO_GL=egl + GPU)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dish_arrange import DishArrangeEnv, SceneConfig, Grasp, GRIPPER_OPEN, pose_to_mat, mat_to_pose  # noqa: E402
from dish_arrange.contracts import euler_xyz_to_quat, HOME_Q  # noqa: E402
from dish_arrange.ik import solve_ik  # noqa: E402


def top_grasp(env, object_id, depth=0.025):
    """A scripted top-down rim pinch, expressed in the object frame.

    TCP z points down into the object, fingers close along the TCP y axis. The
    TCP is centred on the wall opposite the handle so one finger goes inside the
    cup and one outside. Uses the asset's measured rim geometry when available.
    """
    a = env.assets[object_id]
    info = a.meta.get("decomposer_info", {})
    if a.kind == "simple_cup":
        r_out, wall, rim_z = a.meta["radius"], a.meta["wall"], a.height
        handle_deg = 90.0
    else:
        r_out = info.get("rim_outer_radius", a.extents[0] / 2)
        wall = info.get("wall_thickness", 0.004)
        rim_z = info.get("rim_z", a.height)
        handle_deg = info.get("handle_dir_deg") or 90.0
    # Grasp point on the body axis's far side from the handle.
    ang = np.radians(handle_deg + 180.0)
    r_mid = r_out - wall / 2
    p = np.array([r_mid * np.cos(ang), r_mid * np.sin(ang), rim_z - depth])
    # TCP y (closing axis) is radial, TCP z is down, TCP x = z cross y.
    y_axis = np.array([np.cos(ang), np.sin(ang), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    x_axis = np.cross(y_axis, z_axis)
    T = np.eye(4)
    T[:3, :3] = np.stack([x_axis, y_axis, z_axis], 1)
    T[:3, 3] = p
    return Grasp(object_id=object_id, T_obj_tcp=T, width=GRIPPER_OPEN,
                 approach_dir_obj=np.array([0, 0, -1.0]), name="top_rim")


def goto_tcp(env, T_world_tcp, gripper=None, label=""):
    p, q = mat_to_pose(T_world_tcp)
    q_arm, ok, pe, re = solve_ik(env.model, env.data, p, target_quat=q)
    if not ok:
        print(f"  [{label}] IK failed: pos err {pe:.4f} m, rot err {re:.4f} rad")
        return False
    reached = env.move_to(q_arm, gripper, max_steps=300)
    tcp = env.get_tcp_pose()[0]
    print(f"  [{label}] IK ok, servo reached={reached}, tcp err {np.linalg.norm(tcp - p)*1000:.1f} mm, "
          f"forbidden contacts={len(env.forbidden_contacts())}")
    return reached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndf", action="store_true", help="use NDF mugs instead of simple cups")
    ap.add_argument("--n-objects", type=int, default=2)
    ap.add_argument("--resets", type=int, default=5)
    ap.add_argument("--render", type=str, default=None, help="directory to write camera images")
    args = ap.parse_args()

    if args.ndf:
        cfg = SceneConfig.ndf(n_objects=args.n_objects)
    else:
        cfg = SceneConfig.simple(args.n_objects)
    t0 = time.time()
    env = DishArrangeEnv(cfg)
    print(f"Built scene '{cfg.name}': nq={env.model.nq} ngeom={env.model.ngeom} "
          f"objects={env.object_ids} ({time.time()-t0:.1f}s)")
    xml_path = env.save_scene_xml()
    print(f"Saved scene MJCF to {xml_path}")

    # 1. Repeated resets: objects rest on the table, no forbidden contacts, robot at home.
    print(f"\n[1] {args.resets} randomized resets")
    for s in range(args.resets):
        obs = env.reset(seed=s)
        stab = env.check_stability(n_steps=200)
        poses = {k: np.round(v[0], 3).tolist() for k, v in obs["object_poses"].items()}
        assert all(r["stable"] for r in stab.values()), stab
        assert np.allclose(obs["arm_q"], HOME_Q, atol=0.02), obs["arm_q"]
        assert len(env.forbidden_contacts()) == 0
        print(f"  seed {s}: object positions {poses}  supports "
              f"{ {k: r['supports'] for k, r in stab.items()} }")

    # 2. Arm + gripper motion with IK: reach a pre-grasp pose above mug_0, descend, close, lift.
    print("\n[2] Scripted grasp of mug_0 with IK + position servos")
    env.reset(seed=0)
    oid = env.object_ids[0]
    grasp = top_grasp(env, oid)
    T_obj = env.T_world_obj(oid)
    T_tcp_grasp = grasp.tcp_in_world(T_obj)
    T_pre = T_tcp_grasp.copy()
    T_pre[2, 3] += 0.10
    goto_tcp(env, T_pre, gripper=GRIPPER_OPEN, label="pre-grasp")
    goto_tcp(env, T_tcp_grasp, gripper=GRIPPER_OPEN, label="grasp pose")
    for _ in range(60):
        env.step(gripper=0.0)
    print(f"  gripper closed to {env.gripper_width*1000:.1f} mm per finger; "
          f"supports of {oid}: {env.object_supports(oid)}")
    T_lift = T_tcp_grasp.copy()
    T_lift[2, 3] += 0.15
    goto_tcp(env, T_lift, gripper=0.0, label="lift")
    env.settle(200)
    z = env.get_object_pose(oid)[0][2]
    held = "finger" in env.object_supports(oid) and z > 0.05
    print(f"  {oid} height after lift: {z:.3f} m -> {'HELD' if held else 'DROPPED'}")

    # 3. Transport to a rack slot target pose and release (uses the SAME grasp transform).
    print("\n[3] Transport to rack slot_1 and release")
    # Turn the mug so its handle points along the rack x axis (across the slot
    # width) instead of into the neighbouring tine row.
    handle_deg = env.assets[oid].meta.get("decomposer_info", {}).get("handle_dir_deg") or 90.0
    yaw_in_rack = np.radians(-handle_deg)
    slots = env.rack_slot_poses(oid, orientation="upright", yaw_in_rack=yaw_in_rack)
    T_target = slots["slot_1"]
    T_place_tcp = grasp.tcp_in_world(T_target)
    T_place_pre = T_place_tcp.copy()
    T_place_pre[2, 3] += 0.12
    goto_tcp(env, T_place_pre, gripper=0.0, label="pre-place")
    T_place_tcp_lo = T_place_tcp.copy()
    T_place_tcp_lo[2, 3] += 0.01
    goto_tcp(env, T_place_tcp_lo, gripper=0.0, label="place")
    obj_rack = [c for c in env.get_contacts() if c["kind"] == ("object", "rack") and oid in (c["body1"], c["body2"])]
    print(f"  object-rack contacts at place pose: {len(obj_rack)}")
    for _ in range(40):
        env.step(gripper=GRIPPER_OPEN)
    goto_tcp(env, T_place_pre, gripper=GRIPPER_OPEN, label="retreat")
    env.settle(300)
    p_final, q_final = env.get_object_pose(oid)
    err = np.linalg.norm(p_final[:2] - T_target[:2, 3])
    stab = env.check_stability([oid])
    print(f"  final {oid} pos {np.round(p_final, 3).tolist()}, target {np.round(T_target[:3, 3], 3).tolist()}, "
          f"xy err {err*1000:.0f} mm, supports {env.object_supports(oid)}, stable={stab[oid]['stable']}")

    # 4. State save/restore round trip.
    print("\n[4] State save / restore")
    st = env.get_state()
    env.reset(seed=3)
    env.set_state(st)
    p2 = env.get_object_pose(oid)[0]
    print(f"  restored object pos matches: {np.allclose(p2, p_final)}")

    # 5. Point clouds.
    pc = env.get_point_cloud(oid)
    rk = env.get_rack_point_cloud()
    print(f"\n[5] Point clouds: {oid} {pc.shape}, rack {rk.shape}; cloud centroid {np.round(pc.mean(0), 3).tolist()}")

    # 6. Optional rendering.
    if args.render:
        os.makedirs(args.render, exist_ok=True)
        import imageio
        for cam in ["front", "side", "top", "rack_cam"]:
            img = env.render(cam)
            if img is None:
                print("  rendering unavailable on this node")
                break
            imageio.imwrite(os.path.join(args.render, f"{cam}.png"), img)
            print(f"  wrote {args.render}/{cam}.png")
        dpc = env.depth_point_cloud("front")
        if dpc is not None:
            print("  depth cloud sizes:", {k: len(v) for k, v in dpc.items()})
    print("\nSMOKE TEST DONE")


if __name__ == "__main__":
    main()
