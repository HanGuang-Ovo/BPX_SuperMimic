"""能量实验的功率单位、配置互斥、反向传播和物理校准。"""
from copy import deepcopy
import unittest

import torch

from bpx_supermimic.algorithms.differentiable_rewards import TrackingReward
from bpx_supermimic.algorithms.imagination import imagine
from bpx_supermimic.algorithms.real_value import real_value_targets
from bpx_supermimic.config import configure_rewards, load_config, validate
from bpx_supermimic.contract import FRAME
from bpx_supermimic.modules.actor_critic import Actor
from bpx_supermimic.modules.world_model import WorldModel
from bpx_supermimic.tasks.obs_contract import DQ, LAST


class EnergyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.cfg = load_config()
        configure_rewards(self.cfg, motion=False)
        self.cfg["agent"].update(horizon=3, actor_hidden=[32, 16], model_hidden=[16],
                                 imagine_obs_noise=False)
        self.reward = TrackingReward(self.cfg)
        self.state = torch.zeros(4, 238)
        self.state[:, 8] = -1.
        self.state[:, 51:] = -.4
        self.terrain = torch.full((4, 15), -.4)
        self.ctrl = deepcopy(self.cfg)
        configure_rewards(self.ctrl, weight=0.)

    def test_absolute_power_and_command_budget(self):
        # 从两个较大的总回报中相减，双精度保留零速下不足 1e-6 的能量奖励。
        self.state = self.state.double()
        self.state[:, 21:23] = torch.tensor([.05, -.1])  # +1 和 −2 rad/s
        following = self.state.clone()
        following[:, :3] = torch.tensor([[0., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., 0., -.25]])
        following[:, 33:35] = 2.  # 两个力矩都限幅到 30 N·m
        following[:, DQ] = 0.
        following[:, 45:48] = 20.  # 实际速度不影响预算
        parts = {}
        score, _ = self.reward(self.state, following, self.terrain, contributions=parts)
        baseline, _ = TrackingReward(self.ctrl)(self.state, following, self.terrain)
        budget = self.state.new_tensor([10., 55., 55., 37.])
        torch.testing.assert_close(parts["power_w"], torch.full_like(budget, 90.))
        torch.testing.assert_close(parts["budget_w"], budget)
        torch.testing.assert_close(parts["bonus"], .02 * .3 * torch.exp(-90. / budget))
        torch.testing.assert_close(score - baseline, parts["bonus"], atol=1.e-12, rtol=1.e-8)

    def test_standing_and_weak_torque_cost(self):
        following = self.state.clone()
        following[:, LAST] = .1
        score, _ = self.reward(self.state, following, self.terrain)
        # 站立保留普通跟踪和姿态项，静态功率为零但力矩代价仍在。
        height = self.reward.params["base_height_l2"]
        # 测试地形读数 −0.4 对应机身高度 0.42 m，目标高度随实验配置变化。
        height_error = (.42 - height["target_height"]) / height["height_scale"]
        expected = .02 * (
            self.reward.weights["track_lin_vel_xy_exp"]
            + self.reward.weights["track_ang_vel_z_exp"]
            + self.reward.weights["base_height_l2"] * height_error**2
            + self.reward.energy["weight"]
            + self.reward.weights["action_rate_l2"] * 12 * .1**2
            - self.reward.energy["torque_penalty"] * 12 * 2.5**2
        )
        torch.testing.assert_close(score, torch.full_like(score, expected))

    def test_energy_only_gradient_through_actor_and_rollout(self):
        model = WorldModel(self.cfg)
        actor = Actor(self.cfg)
        self.state[:, 0] = 1.
        self.state[:, 21] = .05
        self.state[3, 21] = 1.  # 掩码排除，不应污染功率均值
        sample = (self.state, self.state[:, :FRAME].repeat(1, 10), torch.zeros(1, 4, 12),
                  None, torch.tensor([[True, True, True, False]]))

        def value(state, terrain):
            return state.new_zeros(len(state))

        metrics = {}
        loss, path, _ = imagine(actor, model, value, self.reward, sample, self.cfg["agent"], metrics)
        control, base_path, _ = imagine(actor, model, value, TrackingReward(self.ctrl), sample,
                                        self.ctrl["agent"])
        torch.testing.assert_close(control - loss, metrics["energy/return"])
        torch.testing.assert_close(metrics["energy/budget_w"], torch.tensor(55.))
        self.assertTrue(0. < metrics["energy/power_w"] < 3.)
        self.assertTrue(all(not x.requires_grad for x in metrics.values()))
        for step, base in zip(path, base_path):
            self.assertTrue((step[2][:3] > base[2][:3]).all())  # Critic 收到相同奖励
        (loss - control).backward()
        grad = actor.decoder[-1].weight.grad
        self.assertTrue(grad.isfinite().all())
        self.assertGreater(grad.norm(), 0.)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_calibration_uses_current_command(self):
        before = self.state.clone()
        before[:, 0] = 1.
        before[:, 21] = .05
        after = self.state[:, :49].clone()
        after[:, 33] = .2
        after[:, 48] = -.4
        done = torch.ones(4, dtype=torch.bool)
        window = (before, before[None], after[None], self.terrain, done, done[None])
        returns = real_value_targets(window, WorldModel(self.cfg), lambda s, t: s[:, 0], self.reward, .99)
        after[:, :3] = before[:, :3]
        expected, _ = self.reward(before, after, self.terrain)
        torch.testing.assert_close(returns[2], expected)

    def test_profiles_and_legacy_snapshots(self):
        self.assertIsNone(self.reward.motion)
        old = deepcopy(self.cfg)
        old["agent"].pop("adaptive_energy")
        configure_rewards(old)
        validate(old)
        self.assertIsNone(TrackingReward(old).energy)
        with self.assertRaises(ValueError):
            configure_rewards(old, weight=.1)
        configure_rewards(old, energy=True, weight=.17, torque_penalty=.0001)
        configure_rewards(old)
        validate(old)
        self.assertEqual(old["agent"]["adaptive_energy"]["weight"], .17)
        configure_rewards(old, motion=True)
        validate(old)
        self.assertIsNotNone(TrackingReward(old).energy)
        self.assertIsNotNone(TrackingReward(old).motion)
        configure_rewards(old, energy=False)
        validate(old)
        self.assertIsNone(TrackingReward(old).energy)
        self.assertIsNotNone(TrackingReward(old).motion)
        configure_rewards(old, energy=True, motion=True)
        validate(old)
        self.assertIsNotNone(TrackingReward(old).energy)
        self.assertIsNotNone(TrackingReward(old).motion)
        for key, bad in [("weight", -1.), ("idle_w", 0.), ("yaw_radius_m", float("nan")),
                         ("joules_per_m", -2.), ("torque_penalty", float("inf"))]:
            cfg = deepcopy(self.cfg)
            cfg["agent"]["adaptive_energy"][key] = bad
            with self.assertRaises(ValueError):
                validate(cfg)

    def test_combined_energy_and_motion_reward_and_metrics(self):
        cfg = load_config()
        cfg["agent"].update(horizon=3, actor_hidden=[32, 16], model_hidden=[16],
                            imagine_obs_noise=False)
        configure_rewards(cfg, energy=True, motion=True)
        validate(cfg)
        reward = TrackingReward(cfg)
        self.assertIsNotNone(reward.energy)
        self.assertIsNotNone(reward.motion)
        energy_cfg = deepcopy(cfg)
        configure_rewards(energy_cfg, motion=False)
        energy_only = TrackingReward(energy_cfg)
        state = torch.zeros(4, 238)
        state[:, 0] = 1.
        state[:, 8] = -1.
        state[:, 51:] = -.4
        terrain = torch.full((4, 15), -.4)
        older = torch.zeros(4, 12)
        older[:, 0] = .1
        parts = {}
        both, _ = reward(state, state, terrain, older_action=older, contributions=parts)
        terms = reward.motion_terms(state, state, terrain, older)
        expected_energy, _ = energy_only(state, state, terrain, older_action=older)
        torch.testing.assert_close(
            both, expected_energy + sum(terms.values()) * cfg["control"]["dt"] * cfg["control"]["decimation"])
        for key in ("bonus", "power_w", "budget_w", "action_smoothness", "feet_clearance",
                    "swing_clearance", "stand_ground", "feet_lateral", "near_ground_slip",
                    "vertical_sync"):
            self.assertIn(key, parts)
        model = WorldModel(cfg)
        actor = Actor(cfg)
        sample = (state, state[:, :FRAME].repeat(1, 10), torch.zeros(1, 4, 12),
                  None, torch.tensor([[True, True, True, False]]))
        metrics = {}
        loss, _, _ = imagine(actor, model, lambda s, t: s.new_zeros(len(s)), reward, sample,
                             cfg["agent"], metrics)
        self.assertTrue(torch.isfinite(loss))
        for key in ("energy/return", "energy/power_w", "energy/budget_w",
                    "motion/action_smoothness", "motion/feet_clearance",
                    "motion/swing_clearance", "motion/stand_ground"):
            self.assertIn(key, metrics)
            self.assertTrue(torch.isfinite(metrics[key]))
