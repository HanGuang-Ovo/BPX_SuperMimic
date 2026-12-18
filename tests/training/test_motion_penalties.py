"""验证可微运动代价的物理单位、历史边界、梯度和旧配置。"""
from copy import deepcopy
import unittest

import torch
from torch import nn

from bpx_supermimic.algorithms.differentiable_rewards import TrackingReward
from bpx_supermimic.algorithms.foot_kinematics import foot_height
from bpx_supermimic.algorithms.imagination import imagine
from bpx_supermimic.algorithms.real_value import real_value_targets
from bpx_supermimic.config import configure_rewards, load_config, validate
from bpx_supermimic.contract import FRAME
from bpx_supermimic.modules.world_model import WorldModel
from bpx_supermimic.storage.replay_buffer import ReplayBuffer
from bpx_supermimic.tasks.obs_contract import DQ, LAST, Q


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        configure_rewards(self.cfg, energy=False, motion=True)
        self.cfg["agent"].update(horizon=3, model_hidden=[16], imagine_obs_noise=False)
        self.reward = TrackingReward(self.cfg)
        self.state = torch.zeros(2, 238)
        self.state[:, 8] = -1.
        self.state[:, 51:] = -.4
        self.terrain = torch.full((2, 15), -.4)

    def test_difference_and_units(self):
        before = self.state.clone()
        before[:, 33] = .25
        now = self.state.clone()
        now[:, 33] = .5
        now[1, 2] = .125  # 纯转向不能误判为站立
        now[:, 21] = .05  # 1 rad/s 的变化，20 ms 内等效 50 rad/s²
        older = torch.zeros(2, 12)
        older[1, 0] = .125
        terms = self.reward.motion_terms(before, now, self.terrain, older)
        self.assertEqual(terms["action_smoothness"][0], 0.)
        self.assertAlmostEqual(
            terms["action_smoothness"][1].item(),
            self.reward.weights["action_smoothness_l2"] * .125**2)
        self.assertAlmostEqual(
            terms["joint_acc"][0].item(), self.reward.weights["dof_acc_l2"] * 50**2)
        self.assertAlmostEqual(terms["stand_action_rate"][0].item(), -.1 * .25**2)
        self.assertEqual(terms["stand_action_rate"][1], 0.)
        self.assertLess(terms["stand_foot_speed"][0], 0.)
        self.assertEqual(terms["stand_foot_speed"][1], 0.)

    def test_geometry_and_local_terrain(self):
        state = self.state.double()
        state[:, Q] = -self.reward.feet.default.double()
        state[:, 21] = .05
        feet = self.reward.feet.double()
        pos, velocity = feet(state)
        torch.testing.assert_close(pos[0, 0], state.new_tensor([.2386, .17122, -.4615648]))
        torch.testing.assert_close(pos[0, 3], state.new_tensor([-.2386, -.17122, -.4615648]))
        torch.testing.assert_close(velocity[0, 0], state.new_tensor([0., .4615648, .11522]))
        self.assertEqual(velocity[:, 1:].count_nonzero(), 0)
        terrain = torch.arange(15.).reshape(1, 15)
        xyz = torch.tensor([[[-.4, -.17, 0.], [-.24, 0., 0.], [.12, 0., 0.], [.4, .17, 0.]]])
        expected = torch.tensor([[0., 4., 8.5, 14.]]) / 5. + .5
        torch.testing.assert_close(foot_height(xyz, terrain), expected)

    def test_sync_and_foot_gradients(self):
        now = self.state.clone()
        now[:, 29:33] = .05
        now[1, 29:33] *= torch.tensor([1., -1., -1., 1.])
        terms = self.reward.motion_terms(self.state, now, self.terrain, None)
        self.assertLess(terms["vertical_sync"][0], terms["vertical_sync"][1])
        self.assertAlmostEqual(terms["vertical_sync"][1].item(), 0.)
        now[:, 9:13] = torch.tensor([-.2, .2, -.2, .2])
        now[:, 13:17] = torch.tensor([.35, .35, -.35, -.35])
        now.requires_grad_()
        terms = self.reward.motion_terms(self.state, now, self.terrain, None)
        for key in ("feet_lateral", "feet_longitudinal", "feet_clearance", "swing_clearance",
                    "vertical_sync", "near_ground_slip", "stand_foot_speed", "joint_acc"):
            g, = torch.autograd.grad(terms[key].sum(), now, retain_graph=True)
            self.assertTrue(g.isfinite().all(), key)
            self.assertGreater(g[:, 9:33].abs().sum(), 0., key)

    def test_standing_ground_and_swing_clearance(self):
        terms = self.reward.motion_terms(self.state, self.state, self.terrain, None)
        self.assertEqual(terms["stand_ground"].abs().max().item(), 0.)
        self.assertEqual(terms["swing_clearance"].abs().max().item(), 0.)
        lifted = self.state.clone()
        lifted[:, 19] = -.15  # HL 膝关节相对默认弯曲，单足离地
        lifted.requires_grad_()
        terms = self.reward.motion_terms(self.state, lifted, self.terrain, None)
        self.assertLess(terms["stand_ground"][0].item(), 0.)
        grad, = torch.autograd.grad(terms["stand_ground"].sum(), lifted, retain_graph=True)
        self.assertTrue(grad.isfinite().all())
        self.assertGreater(grad[:, 9:33].abs().sum().item(), 0.)
        moving = lifted.clone()
        moving[:, 0] = 1.
        terms = self.reward.motion_terms(self.state, moving, self.terrain, None)
        self.assertEqual(terms["stand_ground"][0].item(), 0.)

        low = self.state.clone()
        low[:, 25:29] = .05  # 四个髋俯仰关节运动，产生水平足速
        low_terms = self.reward.motion_terms(self.state, low, self.terrain, None)
        self.assertLess(low_terms["swing_clearance"][0].item(), 0.)
        high = low.clone()
        high[:, 17:21] = -.3
        high_terms = self.reward.motion_terms(self.state, high, self.terrain, None)
        self.assertGreater(high_terms["swing_clearance"][0].item(),
                           low_terms["swing_clearance"][0].item())

    def test_actor_gradient_and_history(self):
        # 固定零增量模型，隔离动作路径，验证 a[t-2] 与两次递推均保留梯度。
        model = WorldModel(self.cfg)
        history = self.state[:, :FRAME].repeat(1, 10)
        history[:, FRAME + 33] = .5
        action = nn.Parameter(torch.tensor([.1, .3, -.2]))
        def actor(h):
            return torch.cat((next(sequence).expand(len(h), 1), h.new_zeros(len(h), 11)), dim=1)
        def value(state, terrain):
            return state.new_zeros(len(state))

        sample = (self.state, history, torch.zeros(1, 2, 12), None, torch.ones(1, 2, dtype=torch.bool))
        cfg = deepcopy(self.cfg)
        cfg["agent"].pop("motion_penalties")
        old = TrackingReward(cfg)
        stats = {}
        sequence = iter(action)
        loss, path, _ = imagine(actor, model, value, self.reward, sample, self.cfg["agent"], stats)
        sequence = iter(action)
        baseline, _, _ = imagine(actor, model, value, old, sample, cfg["agent"])
        weights = torch.stack([step[-1][0] for step in path])
        second = torch.cat((action.new_tensor([.5, 0.]), action)).diff(n=2)
        expected = .02 * -self.reward.weights["action_smoothness_l2"] * (weights * second.square()).sum()
        torch.testing.assert_close(-stats["motion/action_smoothness"], expected.detach())
        torch.testing.assert_close(loss - baseline, -sum(stats.values()), atol=1.e-6, rtol=1.e-5)
        rate = torch.cat((action.new_zeros(1), action)).diff()
        expected = expected + .02 * .1 * (weights * rate.square()).sum()
        g, = torch.autograd.grad(loss - baseline, action)
        torch.testing.assert_close(g, torch.autograd.grad(expected, action)[0])
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_physical_replay_matches_reward(self):
        model = WorldModel(self.cfg)
        history = self.state[:, :FRAME].repeat(1, 10)
        history[:, FRAME + 33] = .7
        after = self.state.clone()
        after[:, 33] = .1
        after[:, 21] = .04
        terrain = self.terrain.clone()
        terrain[:, 11] = -.7
        buffer = ReplayBuffer(1, history, real_targets=True)
        done = torch.ones(2, dtype=torch.bool)
        buffer.add(history, self.state, after[:, LAST], after, done, done, terrain)
        sample = buffer.sample_real(2, 1, motion=True)
        def value(state, terrain):
            return state.new_full((len(state),), 10.)
        returns = real_value_targets(sample, model, value, self.reward, .99)[2]
        expected, _ = self.reward(self.state, after, terrain, older_action=history[:, FRAME:][:, LAST])
        torch.testing.assert_close(returns, expected)

    def test_config_and_legacy(self):
        cfg = deepcopy(self.cfg)
        cfg["agent"].pop("motion_penalties")
        validate(cfg)
        self.assertIsNone(TrackingReward(cfg).motion)
        legacy = deepcopy(self.cfg)
        motion = legacy["agent"]["motion_penalties"]
        for key in ("stand_ground", "swing_clearance"):
            motion.pop(key)
        validate(legacy)
        terms = TrackingReward(legacy).motion_terms(self.state, self.state, self.terrain, None)
        self.assertNotIn("stand_ground", terms)
        self.assertNotIn("swing_clearance", terms)
        self.cfg["agent"]["motion_penalties"]["vertical_sync"] = -1.
        with self.assertRaises(ValueError):
            validate(self.cfg)
        self.cfg["agent"]["motion_penalties"]["vertical_sync"] = .75
        self.cfg["agent"]["motion_penalties"]["bogus"] = 1.
        with self.assertRaises(ValueError):
            validate(self.cfg)
