"""Run: python -m unittest dish_arrange.grasp.test_convert_demos"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from . import lndf
from .convert_demos import convert_demo, normalized_fields, _pose


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(
            obj_pcd_ori=np.random.default_rng(4).normal(size=(4096, 3)) * 0.04,
            obj_pose_world=np.r_[[0.4, -0.2, 0.08], Rotation.from_euler("xyz", [0.2, -0.3, 1.1]).as_quat()],
            ee_pose_world=np.r_[[0.45, -0.15, 0.16], Rotation.from_euler("xyz", [0.4, 1.2, -0.3]).as_quat()],
            gripper_pts_uniform=np.random.default_rng(8).normal(size=(1000, 3)) * 0.02,
            shapenet_id=np.asarray("example_mug"), mesh_scale=np.asarray(0.3))

    def test_matches_teammate_recorder_and_recovers_physical_geometry(self):
        source = self.source
        T_obj = _pose(source["obj_pose_world"], "object")
        T_tcp = _pose(source["ee_pose_world"], "tcp")
        world = source["obj_pcd_ori"] @ T_obj[:3, :3].T + T_obj[:3, 3]

        class Scene:
            def T_world_obj(self, oid):
                return T_obj

            def get_point_cloud(self, oid, frame):
                return world

        actual = normalized_fields(source)
        # Compare against the existing pipeline rather than another copy of its formula.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recorded.npz"
            previous = lndf.OBSERVATION.copy()
            try:
                lndf.set_observation("gt")
                lndf.record_demo(Scene(), "mug", np.linalg.inv(T_obj) @ T_tcp, path, "example_mug")
            finally:
                lndf.OBSERVATION.update(previous)
            with np.load(path, allow_pickle=False) as expected:
                for key in expected.files:
                    if key == "shapenet_id":
                        self.assertEqual(actual[key].item(), expected[key].item())
                    else:
                        np.testing.assert_allclose(actual[key], expected[key], atol=1e-7)

        center = actual["normalization_center_world"]
        factor = actual["mesh_scale"].item()
        recovered = center + (actual["obj_pcd_ori"] - center) / factor
        np.testing.assert_allclose(recovered, world[actual["source_point_indices"]], atol=1e-7)
        recovered_tcp = _pose(actual["ee_pose_world"], "tcp")
        recovered_tcp[:3, 3] = center + (recovered_tcp[:3, 3] - center) / factor
        np.testing.assert_allclose(np.linalg.inv(T_obj) @ recovered_tcp, np.linalg.inv(T_obj) @ T_tcp, atol=1e-12)
        radius = np.linalg.norm(actual["obj_pcd_ori"] - center, axis=1).max()
        self.assertAlmostEqual(radius, lndf.REF_RADIUS, places=6)
        np.testing.assert_array_equal(actual["source_gripper_pts_uniform"], source["gripper_pts_uniform"])
        self.assertEqual(actual["source_mesh_scale"].item(), 0.3)

    def test_original_and_existing_destination_are_protected(self):
        with TemporaryDirectory() as directory:
            src, dst = Path(directory) / "original.npz", Path(directory) / "normalized.npz"
            np.savez_compressed(src, **self.source)
            before = src.read_bytes()
            convert_demo(src, dst)
            self.assertEqual(src.read_bytes(), before)
            output = dst.read_bytes()
            with self.assertRaises(FileExistsError):
                convert_demo(src, dst)
            self.assertEqual(dst.read_bytes(), output)
            with self.assertRaises(ValueError):
                convert_demo(src, src)
            with self.assertRaises(ValueError):
                convert_demo(dst, Path(directory) / "twice.npz")

    def test_invalid_geometry_is_rejected(self):
        for patch in (
            {"obj_pcd_ori": np.zeros((100, 3))},
            {"obj_pcd_ori": np.full((100, 3), np.nan)},
            {"ee_pose_world": np.zeros(7)},
            {"mesh_scale": np.asarray(-1.0)},
        ):
            with self.subTest(patch=list(patch)), self.assertRaises(ValueError):
                normalized_fields({**self.source, **patch})


if __name__ == "__main__":
    unittest.main()
