"""Check the inference boundary without running the neural optimizer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import lndf


class ScalingTests(unittest.TestCase):
    def test_physical_and_normalized_modes_preserve_the_same_world_pose(self):
        world = np.random.default_rng(8).normal(size=(100, 3)) * 0.08 + [0.5, 0.1, 0.1]
        T_obj = np.eye(4)
        T_obj[:3, :3] = Rotation.from_euler("z", 0.7).as_matrix()
        T_obj[:3, 3] = [0.5, 0.1, 0.02]
        T_tcp = np.eye(4)
        T_tcp[:3, :3] = Rotation.from_euler("xyz", [0.4, -0.7, 0.8]).as_matrix()
        T_tcp[:3, 3] = [0.56, 0.14, 0.13]
        scene = SimpleNamespace(assets={"mug": SimpleNamespace(meta={})},
                                T_world_obj=lambda oid: T_obj)
        calls = []
        mode = False

        def worker(jobs):
            calls.append(jobs)
            with np.load(jobs[0]["target"]) as target:
                actual = target["obj_pcd_ori"]
                np.testing.assert_array_equal(target["obj_pose_world"], [0, 0, 0, 0, 0, 0, 1])
            predicted = T_tcp.copy()
            if mode:
                center, factor = lndf.normalize(world)
                np.testing.assert_allclose(actual, center + factor * (world - center), atol=1e-7)
                predicted[:3, 3] = center + factor * (T_tcp[:3, 3] - center)
            else:
                np.testing.assert_allclose(actual, world, atol=1e-7)
            np.savez_compressed(jobs[0]["output"], candidates=[predicted], losses=[0.1])

        with TemporaryDirectory() as directory:
            root = Path(directory)
            demo = root / "demo.npz"
            demo.touch()
            with patch.object(lndf, "CACHE_DIR", root / "cache"), \
                 patch.object(lndf, "demo_files", return_value=[demo]), \
                 patch.object(lndf, "observed_cloud", return_value=world), \
                 patch.object(lndf, "_run", side_effect=worker):
                for mode in (False, True):
                    result = lndf.predict(scene, "mug", normalize_cloud=mode)
                    np.testing.assert_allclose(T_obj @ result[0].T_obj_tcp, T_tcp, atol=1e-12)
                self.assertEqual(len(calls), 2, "Different scaling modes must not share cached predictions")
                self.assertNotEqual(calls[0][0]["key"], calls[1][0]["key"])


if __name__ == "__main__":
    unittest.main()
