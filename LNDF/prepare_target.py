"""Export a fresh NDF mug scene using the main simulator's Python environment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import numpy as np
    from dish_arrange import DishArrangeEnv, SceneConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mug-id", required=True)
    parser.add_argument("--scale", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.scale) or args.scale <= 0:
        parser.error("Scale must be positive and finite.")
    try:
        env = DishArrangeEnv(SceneConfig.ndf([args.mug_id], scale=args.scale))
        env.reset(seed=args.seed)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))
    asset = env.assets["mug_0"]
    pos, quat = env.get_object_pose("mug_0")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Our LNDF files store xyz+xyzw; the simulator supplies wxyz.
    np.savez_compressed(args.output,
                        obj_pcd_ori=env.get_point_cloud("mug_0", frame="object"),
                        obj_pose_world=np.r_[pos, quat[1:], quat[0]],
                        shapenet_id=np.asarray(asset.meta["full_id"]),
                        mesh_scale=np.asarray(asset.meta["scale"]))
    print(f"Prepared mug {asset.meta['full_id']} at {np.round(pos, 4)}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
