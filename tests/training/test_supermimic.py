"""纯 CPU 的算法回归，不启动仿真器。"""
from copy import deepcopy
import unittest

import torch

from bpx_supermimic.algorithms.differentiable_rewards import TrackingReward
from bpx_supermimic.algorithms.imagination import imagine
from bpx_supermimic.algorithms.policy_learner import lambda_returns
from bpx_supermimic.algorithms.supermimic_runner import SuperMimicRunner
from bpx_supermimic.algorithms.terrain_sampler import TerrainSampler
from bpx_supermimic.config import load_config, validate
from bpx_supermimic.modules.norm import RunningNorm
from bpx_supermimic.storage.history_buffer import push
from bpx_supermimic.storage.replay_buffer import ReplayBuffer


class AlgorithmTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.cfg = load_config()
        self.cfg["agent"].update(model_hidden=[32], actor_hidden=[32, 16], critic_hidden=[32],
                                 model_horizon=4, policy_batch=8, model_batch=8, model_updates=1, policy_updates=1)
        self.runner = SuperMimicRunner(self.cfg, "cpu")
        self.state = torch.zeros(4, 238)
        self.state[:, 8] = -1.
        self.state[:, 0] = 1.
        self.state[:, 51:] = -.4
        self.history = self.state[:, :45].repeat(1, 10)
        self.buffer = ReplayBuffer(5, self.history)
        for i in range(8):
            action = torch.full((4, 12), i * .1)
            target = self.state.clone()
            target[:, 45] = 0.1 * (i + 1)
            self.buffer.add(self.history, self.state, action, target, torch.tensor([i == 4]*4))

    def test_ring_and_reset(self):
        _, _, actions, _, mask = self.buffer.sample(8, 5)
        torch.testing.assert_close(actions[:, 0, 0], torch.tensor([.3, .4, 0., 0., 0.]))
        self.assertEqual(mask[:, 0].tolist(), [True, True, False, False, False])
        history = push(self.history, self.state[:, :45], torch.tensor([True, False, True, False]))
        self.assertEqual(history[0, 45:].count_nonzero(), 0)
        torch.testing.assert_close(history[1], self.history[1])

    def test_terrain_axes_and_gradient(self):
        pose = torch.zeros(4, 4, requires_grad=True)
        self.state[:, 51:] = torch.arange(187)
        height = TerrainSampler()(self.state, pose)[:, 7]
        torch.testing.assert_close(height, torch.full((4,), 93.))
        height.sum().backward()
        torch.testing.assert_close(pose.grad[0], torch.tensor([10., 170., 5., 0.]))

    def test_velocity_gradient_through_frozen_dynamics(self):
        r = self.runner
        r.agent["trust_penalty"] = 0.
        r.update(self.buffer)
        for param in r.target.parameters():
            param.zero_()

        def forward_only(previous, state, terrain):
            return state[:, 45], torch.ones(len(state))

        loss, _, _ = imagine(r.actor, r.model, r.target, forward_only, self.buffer.sample(4, 1), r.agent)
        loss.backward()
        self.assertGreater(r.actor.decoder[-1].weight.grad.norm(), 0.)
        self.assertTrue(all(p.grad is None and p.requires_grad for p in r.model.parameters()))

    def test_three_updates(self):
        self.runner.agent["wm_only_iters"] = 1
        initial = {k: [p.detach().clone() for p in net.parameters()]
                   for k, net in self.runner.networks.items()}
        warmup = self.runner.update(self.buffer)
        self.assertNotIn("policy/return", warmup)
        self.assertEqual(warmup["training/policy_active"], 0)
        for k, net in self.runner.networks.items():
            changed = any(not torch.equal(old, new) for old, new in zip(initial[k], net.parameters()))
            self.assertEqual(changed, k == "model")
        before = {k: next(net.parameters()).detach().clone() for k, net in self.runner.networks.items()}
        metrics = self.runner.update(self.buffer)
        self.assertEqual(metrics["training/policy_active"], 1)
        torch.testing.assert_close(metrics["policy/return"], metrics["policy/short_return"] + metrics["policy/tail_return"])
        self.assertTrue(all(torch.isfinite(torch.as_tensor(v)) for v in metrics.values()))
        expected_steps = self.runner.agent["critic_epochs"] * self.runner.agent["critic_minibatches"]
        self.assertEqual(next(iter(self.runner.optimizers["critic"].state.values()))["step"], expected_steps)
        for k, net in self.runner.networks.items():
            self.assertFalse(torch.equal(before[k], next(net.parameters())), k)

    def test_lambda_returns(self):
        rewards = torch.tensor([1., 2.])
        values = torch.tensor([0., 8.])
        result = lambda_returns(rewards, torch.tensor([.5, .5]), values, torch.tensor(4.), .5)
        torch.testing.assert_close(result, torch.tensor([4., 4.]))

    def test_running_norm_merge_mask_and_state(self):
        norm = RunningNorm(2)
        norm.update(torch.tensor([[0., 2.], [2., 4.]]))
        torch.testing.assert_close(norm.mean, torch.tensor([1., 3.]))
        torch.testing.assert_close(norm.var, torch.tensor([1., 1.]))
        norm.update(torch.tensor([[100., 100.], [4., 6.]]), mask=torch.tensor([False, True]))
        torch.testing.assert_close(norm.mean, torch.tensor([2., 4.]))
        restored = RunningNorm(2)
        restored.load_state_dict(norm.state_dict())
        torch.testing.assert_close(restored.mean, norm.mean)
        torch.testing.assert_close(restored(restored.mean), torch.zeros(2), rtol=0., atol=1e-5)

    def test_new_reward_scales_by_dt_and_penalizes_limits(self):
        cfg = self.cfg
        cfg["agent"].pop("adaptive_energy")
        cfg["agent"].pop("motion_penalties", None)
        cfg["agent"]["survival_bonus"] = 0.
        cfg["agent"]["posture_penalty"] = 0.
        cfg["agent"]["standing_posture_penalty"] = 0.
        cfg["agent"]["action_penalty"] = 0.
        old = deepcopy(cfg)
        old["rewards"]["dt_scale"] = False
        state = torch.zeros(2, 48)
        state[:, 0] = 1.
        state[:, 8] = -1.
        terrain = torch.full((2, 15), -.4)
        new_score, new_alive = TrackingReward(cfg)(state, state, terrain)
        old_score, old_alive = TrackingReward(old)(state, state, terrain)
        torch.testing.assert_close(new_score, old_score * cfg["control"]["dt"] * cfg["control"]["decimation"])
        torch.testing.assert_close(new_alive, old_alive)
        bent = state.clone()
        bent[:, 9] = 1.7  # 髋俯仰超出相对默认角的 URDF 限位
        score_bent, _ = TrackingReward(cfg)(state, bent, terrain)
        score_straight, _ = TrackingReward(cfg)(state, state, terrain)
        self.assertLess(float(score_bent[0]), float(score_straight[0]))

    def test_legacy_config_keeps_original_modules_and_reward(self):
        cfg = self.cfg
        for key in ("obs_normalize", "critic_normalize", "wm_normalize",
                    "use_target_critic", "imagine_obs_noise", "lr_decay_iters",
                    "lr_final_frac", "actor_ramp_iters", "standing_posture_penalty",
                    "adaptive_energy", "motion_penalties"):
            cfg["agent"].pop(key, None)
        cfg["rewards"].pop("dt_scale", None)
        validate(cfg)
        runner = SuperMimicRunner(cfg, "cpu")
        self.assertIsNone(runner.actor.obs_norm)
        self.assertIsNone(runner.critic.input_norm)
        self.assertFalse(runner.model.norm_io)
        self.assertFalse(runner.reward.dt_scale)
        runner.set_learning_rates(0)
        self.assertEqual(runner.optimizers["actor"].param_groups[0]["lr"], cfg["agent"]["actor_lr"])

    def test_normalization_updates_and_learning_schedule(self):
        runner = self.runner
        runner.update(self.buffer)
        self.assertGreater(float(runner.model.in_norm.count), 0.)
        self.assertGreater(float(runner.model.out_norm.count), 0.)
        history = self.history.reshape(-1, 45)
        runner.actor.obs_norm.update(history)
        self.assertGreater(float(runner.actor.obs_norm.count), 0.)
        runner.set_learning_rates(0)
        early = runner.optimizers["model"].param_groups[0]["lr"]
        runner.set_learning_rates(5000)
        middle = runner.optimizers["model"].param_groups[0]["lr"]
        runner.set_learning_rates(10000)
        late = runner.optimizers["model"].param_groups[0]["lr"]
        self.assertGreater(early, middle)
        self.assertGreater(middle, late)
        self.assertAlmostEqual(late / early, 0.03, places=6)
        self.assertLess(runner.optimizers["actor"].param_groups[0]["lr"], early)
