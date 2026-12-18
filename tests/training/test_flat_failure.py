"""平地硬失败、软存活梯度与历史快照的回归。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from bpx_supermimic.algorithms.differentiable_rewards import TrackingReward
from bpx_supermimic.config import load_config, validate
from bpx_supermimic.tasks.flat_failure import flat_tilt_enabled, flat_tilt_failure, upright_threshold


class FlatFailureTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg["terrain"]["proportions"] = [0.0] * 6 + [1.0]

    def test_gate(self):
        self.assertTrue(flat_tilt_enabled(self.cfg))
        self.assertFalse(flat_tilt_enabled(load_config()))
        old = deepcopy(self.cfg)
        old["task"].pop("flat_failure_alignment")
        self.assertFalse(flat_tilt_enabled(old))
        self.cfg["task"]["flat_failure_alignment"] = False
        self.assertFalse(flat_tilt_enabled(self.cfg))
        self.cfg["task"]["flat_tilt_softness"] = 0.
        with self.assertRaises(ValueError):
            validate(self.cfg)

    def test_hard_and_soft_thresholds_share_boundary_and_gradient(self):
        limit = self.cfg["task"]["tilt_limit"]
        angles = torch.tensor([0., limit-.02, limit, limit+.02, .75], requires_grad=True)
        gravity = torch.stack((angles.sin(), angles*0., -angles.cos()), 1)
        robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity))
        env = SimpleNamespace(scene={"robot": robot})
        hard = flat_tilt_failure(env, upright_threshold(limit))
        self.assertEqual(hard.tolist(), [False, False, False, True, True])
        state = torch.cat((torch.zeros(5, 6), gravity, torch.zeros(5, 39)), 1)
        terrain = torch.full((5, 15), -.4)
        score, survival = TrackingReward(self.cfg)(state, state, terrain)
        old = deepcopy(self.cfg)
        old["task"].pop("flat_failure_alignment")
        score_old, survival_old = TrackingReward(old)(state, state, terrain)
        torch.testing.assert_close(score, score_old)
        self.assertGreater(float(survival[0]), .99)
        self.assertAlmostEqual(float(survival[2]), .4986, places=3)
        self.assertGreater(float(survival_old[2]), .99)
        self.assertLess(float(survival[4]), .001)
        survival[2].backward()
        self.assertTrue(angles.grad.isfinite().all())
        self.assertLess(float(angles.grad[2]), -1.)
