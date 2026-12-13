"""Regression checks for geometric recognition from unlabeled world-frame points."""
import unittest

import numpy as np

from .recognition import recognize_points


class RecognitionTests(unittest.TestCase):
    def test_separated_clouds_and_handle_heading(self):
        rng = np.random.default_rng(43)
        angles = rng.uniform(-np.pi, np.pi, 6500)
        levels = rng.uniform(.04, 1, len(angles))
        unit_xy = np.column_stack((np.cos(angles), np.sin(angles)))
        mug = np.column_stack((.04 * unit_xy, .10 * levels))
        t = np.linspace(-np.pi / 2, np.pi / 2, 500)
        # Put the handle along -X to check the LNDF frame as well as the class.
        handle = np.column_stack((-.039 - .025 * np.cos(t), rng.normal(0, .002, len(t)),
                                  .05 + .033 * np.sin(t)))
        bowl = np.column_stack(((.03 + .028 * levels[:, None]) * unit_xy, .06 * levels))
        cloud = np.vstack((mug, handle, bowl + [.2, .1, 0], mug + [.4, 0, 0]))
        observed = recognize_points(rng.permutation(cloud))
        self.assertEqual([d.category for d in observed], ["mug", "bowl", "unknown"])
        self.assertLess(observed[0].pose[0, 1], -.98)
        np.testing.assert_allclose(observed[1].pose[:2, 3], [.2, .1], atol=.002)
        self.assertIsNone(observed[2].pose)
