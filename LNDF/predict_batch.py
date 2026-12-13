"""Batch LNDF grasp optimization on CPU, with the final loss of every start.

Called by ``dish_arrange.grasp.lndf`` in this Python 3.10 environment. The network
weights stay frozen: each job conditions the optimizer on a set of demonstration
NPZs and optimizes gripper poses for one target point cloud.

    python predict_batch.py job.json

``job.json``: {"weights": path, "jobs": [{"demos": [npz, ...], "target": npz,
"output": npz, "starts": int, "iterations": int, "queries": int, "seed": int}]}.
Each output NPZ holds ``candidates`` (M, 4, 4) world TCP poses, ``losses`` (M,)
and ``best_index``. Upstream writes large HTML visualizations; they go to a
temporary directory that is deleted.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "lndf_robot/src"
sys.path.insert(0, str(SOURCE))
os.environ["LNDF_SOURCE_DIR"] = str(SOURCE / "ndf_robot")


def load(path, keys):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in keys}


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    from ndf_robot.model.conv_occupancy_net.conv_occupancy_net import ConvolutionalOccupancyNetwork
    from ndf_robot.opt.optimizer_lite import Demo, OccNetOptimizer
    from ndf_robot.utils import util

    torch.set_num_threads(int(spec.get("threads", 6)))
    model = ConvolutionalOccupancyNetwork(latent_dim=128, return_features=True, sigmoid=False, acts="last")
    model.load_state_dict(torch.load(spec["weights"], map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)

    scratch = Path(tempfile.mkdtemp(prefix="lndf_viz_"))
    cwd = os.getcwd()
    os.chdir(scratch)
    try:
        for job in spec["jobs"]:
            if job.get("manual"):
                from manual_predict import run_job
                run_job(model, job)
                continue
            torch.manual_seed(job["seed"])
            np.random.seed(job["seed"])
            demos = [load(p, ("obj_pcd_ori", "obj_pose_world", "ee_pose_world", "gripper_pts_uniform",
                              "shapenet_id")) for p in job["demos"]]
            query = demos[0]["gripper_pts_uniform"][:job["queries"]].astype(np.float32)
            optimizer = OccNetOptimizer(
                model, query_pts=query, query_pts_override=True, opt_iterations=job["iterations"],
                M_override=job["starts"], rand_translate=True, viz_path=str(scratch), use_tsne=False)
            optimizer.n_query_points = len(query)
            for demo in demos:
                optimizer.add_demo(Demo(
                    obj_pts=demo["obj_pcd_ori"], query_pts=query, obj_pose_world=demo["obj_pose_world"],
                    query_pose_world=demo["ee_pose_world"], obj_shapenet_id=demo["shapenet_id"].item()))
            optimizer.process_demos()

            # Upstream does not return per-start losses. The last M loss_fn calls of the
            # loop are the final losses of the M starts (before the last gradient step).
            recorded = []
            loss_fn = optimizer.loss_fn

            def recording(*args, **kwargs):
                value = loss_fn(*args, **kwargs)
                recorded.append(float(value.detach().cpu()))
                return value

            optimizer.loss_fn = recording
            target = load(job["target"], ("obj_pcd_ori", "obj_pose_world"))
            world = util.apply_pose_numpy(target["obj_pcd_ori"], target["obj_pose_world"])
            transforms, best = optimizer.optimize_transform_implicit(world, viz_path=str(scratch), ee=True)
            M = len(transforms)
            losses = np.asarray(recorded[-M:], dtype=np.float64)
            Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(job["output"], candidates=np.asarray(transforms), losses=losses,
                                best_index=int(best))
            print(f"lndf: {Path(job['target']).name}: {M} starts, best loss {losses.min():.4f}", flush=True)
    finally:
        os.chdir(cwd)
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
