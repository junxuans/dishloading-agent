"""Convert Kirill's physical-scene demos to the normalized utensil LNDF convention.

Run from the repository root with the main simulation Python:
    python -m dish_arrange.grasp.convert_demos

Original files remain the source for visualization / pose_from_demo. Converted
files are for descriptor conditioning, selected with demo_category="mug_manual".
No physics validation or model training is performed by this conversion.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .lndf import (DEMO_DIR, N_CLOUD, QUERY, REF_RADIUS, ROOT,
                   _identity_pose, _scale_cloud, _scale_pose, _xyzw, normalize)

CONVENTION = "lndf_normalized_world_v1"
SOURCE_DIR = ROOT / "LNDF/demonstrations"


def _points(value, name):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{name} must be a nonempty finite (N, 3) array")
    return points


def _pose(value, name):
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-12:
        raise ValueError(f"{name} must be finite xyz+xyzw with a nonzero quaternion")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def normalized_fields(source: dict) -> dict:
    """Convert original collect.py fields; points are already in physical meters.

    Like lndf.record_demo: sample at most N_CLOUD points, scale about their world
    centroid to REF_RADIUS, scale only the TCP translation, and use shared QUERY.
    mesh_scale becomes the normalization factor (not the ShapeNet asset scale).
    Original pose/scale/query metadata are retained under source_* keys.
    """
    if "demo_convention" in source:
        raise ValueError("Demo already has a convention marker; use the original collect.py file")
    points = _points(source["obj_pcd_ori"], "obj_pcd_ori")
    _points(source["gripper_pts_uniform"], "gripper_pts_uniform")
    T_obj = _pose(source["obj_pose_world"], "obj_pose_world")
    T_tcp = _pose(source["ee_pose_world"], "ee_pose_world")
    scale = np.asarray(source["mesh_scale"])
    if scale.size != 1 or not np.isfinite(scale).all() or float(scale.item()) <= 0:
        raise ValueError("mesh_scale must be a positive finite scalar")
    identity = np.asarray(source["shapenet_id"])
    if identity.size != 1 or identity.dtype.kind not in "US" or not str(identity.item()):
        raise ValueError("shapenet_id must be a nonempty string scalar")

    # Physical scale is already baked into the stored object-local points.
    world = points @ T_obj[:3, :3].T + T_obj[:3, 3]
    indices = np.arange(len(world))
    if len(world) > N_CLOUD:
        indices = np.random.default_rng(0).choice(len(world), N_CLOUD, replace=False)
    world = world[indices]
    if np.max(np.linalg.norm(world - world.mean(0), axis=1)) <= 1e-12:
        raise ValueError("Cannot normalize a zero-radius object cloud")
    center, factor = normalize(world)
    fields = dict(
        obj_pcd_ori=_scale_cloud(world, center, factor),
        obj_pose_world=_identity_pose(),
        ee_pose_world=_xyzw(_scale_pose(T_tcp, center, factor)),
        gripper_pts_uniform=QUERY.copy(),
        shapenet_id=identity.copy(),
        mesh_scale=np.asarray(factor),
        demo_convention=np.asarray(CONVENTION),
        normalization_center_world=center,
        normalization_radius=np.asarray(REF_RADIUS),
        source_point_indices=indices,
    )
    for key in ("obj_pose_world", "ee_pose_world", "mesh_scale", "gripper_pts_uniform"):
        fields[f"source_{key}"] = np.asarray(source[key]).copy()
    return fields


def convert_demo(source: str | Path, destination: str | Path) -> Path:
    """Write a normalized copy, refusing to overwrite any existing file."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Source and destination must differ")
    with np.load(source, allow_pickle=False) as data:
        fields = normalized_fields(dict(data))
    fields["source_file"] = np.asarray(str(source))
    fields["source_sha256"] = np.asarray(hashlib.sha256(source.read_bytes()).hexdigest())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **fields)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE_DIR, help="Original demo file or directory")
    parser.add_argument("--category", default="mug_manual", help="Separate demo group for lndf.predict")
    args = parser.parse_args()
    if args.category in ("", ".", "..", "all") or "/" in args.category or "\\" in args.category:
        parser.error("--category must be one directory name, other than 'all'")
    source = args.source.expanduser().resolve()
    files = [source] if source.is_file() else sorted(source.glob("grasp_demo_*.npz"))
    if not files:
        parser.error(f"No grasp_demo_*.npz files in {source}")
    outputs = [DEMO_DIR / args.category / path.name for path in files]
    # Check the whole batch before creating files. A rerun cannot silently replace demos.
    for path, out in zip(files, outputs):
        if out.exists():
            parser.error(f"Already exists: {out}; select another --category for a new conversion")
        with np.load(path, allow_pickle=False) as data:
            normalized_fields(dict(data))
    for path, out in zip(files, outputs):
        convert_demo(path, out)
        print(out)
    print(f"Converted {len(files)} demos. Use demo_category={args.category!r}. Originals unchanged.")


if __name__ == "__main__":
    main()
