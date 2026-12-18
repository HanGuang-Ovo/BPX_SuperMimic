"""验证数据隔离、真实回报边界、开环误差和旧配置兼容性。"""
from pathlib import Path
import tempfile
import unittest

import torch

from bpx_supermimic.algorithms.real_value import real_value_targets
from bpx_supermimic.algorithms.supermimic_runner import SuperMimicRunner
from bpx_supermimic.algorithms.wm_learner import model_loss
from bpx_supermimic.algorithms.wm_validator import WorldModelValidator
from bpx_supermimic.config import load_config, validate
from bpx_supermimic.storage.replay_buffer import ReplayBuffer
from bpx_supermimic.storage.validation_dataset import VERSION, record_window, signature


class Environment:
    def __init__(self):
        self.state = torch.zeros(3, 238)
        self.state[:, 8] = -1.
        self.state[:, 51:] = -.4
        self.history = self.state[:, :45].repeat(1, 10)
        self.step_number = 0

    def step(self, action):
        self.step_number += 1
        target = self.state.clone()
        target[:, 45] += 1.
        done = torch.tensor([True, True, False]) & (self.step_number == 2)
        self.state = target.clone()
        self.state[done, 45] = 1000.
        return target, done, None, done & torch.tensor([True, False, False])


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.runner = SuperMimicRunner(self.cfg, "cpu")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "val.pt"
        self.data = record_window(Environment(), lambda history: torch.zeros(3, 12), 4)
        ids = torch.zeros(3, dtype=torch.long)
        self.data.update(signature=signature(self.cfg), version=VERSION, level=ids,
                         terrain=ids, source=ids, terrain_names=["flat"], source_names=["zero"])
        torch.save(self.data, self.path)

    def test_windows(self):
        self.assertEqual(self.data["states"][0, :, 45].tolist(), [0., 1., 2., 0., 0.])
        self.assertTrue(self.data["terminated"][0, 1])
        self.assertTrue(self.data["truncated"][1, 1])
        self.data["valid"][0, 2] = True
        torch.save(self.data, self.path)
        with self.assertRaises(ValueError):
            WorldModelValidator(self.path, self.cfg)

    def test_open_loop(self):
        model = self.runner.model
        for param in model.parameters():
            param.data.zero_()
        rng = torch.get_rng_state()
        metrics = WorldModelValidator(self.path, self.cfg, 2).evaluate(model, self.runner.reward)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertEqual(metrics["validation/transitions"], 8)
        self.assertEqual(metrics["validation_count/step_4"], 1)
        self.assertEqual(metrics["validation_velocity/rmse_4step"], 2.)
        states = self.data["states"]
        truth = torch.cat((states[:, 1:, :48], states[:, 1:, 144:145]), 2).transpose(0, 1)
        sample = (states[:, 0], None, self.data["actions"].transpose(0, 1), truth, self.data["valid"].T)
        self.assertAlmostEqual(metrics["validation/loss"], model_loss(model, sample).item(), places=5)
        self.cfg["control"]["kp"] += 1.
        with self.assertRaises(ValueError):
            WorldModelValidator(self.path, self.cfg)

    def test_real_terminal_and_timeout(self):
        env = Environment()
        buffer = ReplayBuffer(4, env.history, real_targets=True)
        for _ in range(4):
            state = env.state
            action = torch.zeros(3, 12)
            target, done, _, term = env.step(action)
            buffer.add(env.history, state, action, target, done, term, torch.zeros(3, 15))
        torch.manual_seed(7)
        sample = buffer.sample_real(64, 4)

        def reward(previous, state, terrain):
            return torch.ones(len(state)), torch.ones(len(state))

        def value(state, terrain):
            return state[:, 45]

        _, _, returns, valid, terminal = real_value_targets(sample, self.runner.model, value, reward, .5)
        self.assertTrue(valid.all())
        self.assertTrue(terminal.any())
        self.assertEqual(set(returns.tolist()), {1.5, 2., 2.125})
        self.assertTrue((returns[terminal] == 1.5).all())

    def test_legacy_and_invalid_parameters(self):
        agent = self.cfg["agent"]
        for key in list(agent):
            if key.startswith(("wm_only", "real_critic", "critic_epochs", "critic_minibatches")):
                del agent[key]
        validate(self.cfg)
        agent.update(real_critic_weight=1., real_critic_window=1000)
        with self.assertRaises(ValueError):
            validate(self.cfg)
