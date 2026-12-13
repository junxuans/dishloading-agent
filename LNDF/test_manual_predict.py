"""Run with LNDF/.venv/bin/python -m unittest discover -s LNDF -p test_manual_predict.py."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from manual_predict import prepare_inputs, matrix_from_6d, descriptor_loss, object_frame, initialize_poses


class ManualInputTests(unittest.TestCase):
    def test_world_rotation_does_not_change_inference_geometry(self):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('xyz', [0.2, 0.4, 1.3]).as_matrix()
        T[:3, 3] = [0.5, -0.2, 0.07]
        cloud = np.random.default_rng(3).normal(size=(100, 3)) * 0.07
        grasp = np.eye(4)
        grasp[:3, :3] = Rotation.from_euler('xyz', [0.1, 0.6, 0.8]).as_matrix()
        grasp[:3, 3] = [0.01, 0.12, 0.09]
        scene = dict(world=cloud @ T[:3, :3].T + T[:3, 3], T_obj=T, T_tcp=T @ grasp)
        result = object_frame(scene)
        np.testing.assert_allclose(result['world'], cloud, atol=1e-12)
        np.testing.assert_allclose(result['T_tcp'], grasp, atol=1e-12)
        np.testing.assert_allclose(T @ result['T_tcp'], scene['T_tcp'], atol=1e-12)

    def test_object_and_query_geometry_share_one_scale(self):
        rng = np.random.default_rng(1)
        query = rng.uniform(-0.03, 0.03, (100, 3))
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('xyz', [0.2, 1.1, 0.7]).as_matrix()
        T[:3, 3] = [0.5, 0.3, 0.18]
        world = rng.uniform(-0.1, 0.1, (500, 3)) + [0.5, 0.2, 0.1]
        demo = dict(world=world, T_tcp=T, query=query)
        target = dict(world=world + [0.3, -0.1, 0.02])
        p = prepare_inputs([demo], target, 100)
        scale = p['scale']
        self.assertLess(scale, 1)
        for a in (p['target'], p['demo_points'][0], p['demo_queries'][0]):
            self.assertLess(np.linalg.norm(a, axis=1).max(), 0.055)
        np.testing.assert_allclose(p['target']/scale + p['center'], target['world'], atol=1e-12)
        tcp_net = scale * (T[:3, 3] - world.mean(0))
        full_query_net = p['query_net'] @ T[:3, :3].T + tcp_net
        np.testing.assert_allclose(full_query_net, p['demo_queries'][0], atol=1e-12)
        np.testing.assert_allclose(p['query_net']/scale, query, atol=1e-12)
        # Recentered world translation must not change the scale or geometry.
        moved = {**demo, 'world': world + [1, 2, 3], 'T_tcp': T.copy()}
        moved['T_tcp'][:3, 3] += [1, 2, 3]
        other = prepare_inputs([moved], target, 100)
        self.assertAlmostEqual(other['scale'], scale)
        np.testing.assert_allclose(other['demo_queries'][0], p['demo_queries'][0], atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'Enable NORMALIZE'):
            prepare_inputs([demo], target, 100, normalize=False)

    def test_incompatible_demos_are_not_averaged(self):
        prototypes = torch.tensor([[[-1., -1.]], [[1., 1.]]])
        features = torch.tensor([[[0., 0.]], [[0.8, 0.8]]], requires_grad=True)
        loss, match = descriptor_loss(features, prototypes)
        np.testing.assert_allclose(loss.detach(), [1., 0.2], atol=1e-6)
        self.assertEqual(match[1].item(), 1)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue((features.grad[1] < 0).all())

    def test_demo_initialization_is_labeled_and_optional(self):
        T = np.eye(4)
        T[:3, 3] = [0.01, 0.12, 0.09]
        demos = [dict(T_tcp=T, shape='same', path='reference.npz')]
        prepared = dict(target=np.zeros((10, 3)), center=np.array([0., 0., 0.05]), scale=0.25)
        target = dict(shape='same')
        R, t, sources = initialize_poses(demos, target, prepared, 4, np.random.default_rng(0), True)
        np.testing.assert_allclose(t[0], 0.25 * (T[:3, 3] - prepared['center']))
        self.assertEqual(sources, ['reference.npz', 'random_surface', 'random_surface', 'random_surface'])
        _, _, sources = initialize_poses(demos, target, prepared, 4, np.random.default_rng(0), False)
        self.assertEqual(sources, ['random_surface'] * 4)

    def test_rotation_is_rigid_and_differentiable(self):
        six = torch.tensor([[1., 0.2, 0.1, 0.1, 0.8, 0.5]], requires_grad=True)
        R = matrix_from_6d(six)
        np.testing.assert_allclose((R.transpose(-1, -2) @ R).detach(), np.eye(3)[None], atol=1e-6)
        self.assertAlmostEqual(torch.det(R)[0].item(), 1., places=6)
        R[0, 0, 0].backward()
        self.assertTrue(torch.isfinite(six.grad).all())
        self.assertGreater(six.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
