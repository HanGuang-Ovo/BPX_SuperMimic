"""动态平地指令、制动回放和变指令想象的 CPU 回归。"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from bpx_supermimic.algorithms.imagination import imagine
from bpx_supermimic.algorithms.supermimic_runner import SuperMimicRunner
from bpx_supermimic.algorithms.wm_learner import weighted_model_loss
from bpx_supermimic.algorithms.wm_validator import WorldModelValidator
from bpx_supermimic.config import configure_dynamic_commands, load_config, validate
from bpx_supermimic.storage.replay_buffer import ReplayBuffer
from bpx_supermimic.storage.validation_dataset import VERSION, signature
from bpx_supermimic.tasks.mdp.dynamic_commands import (
    ACCEL, BRAKE, DECEL, RECOVERY, REVERSE, STEADY, DynamicCommands,
)


class DynamicTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.cfg = load_config()
        self.dynamic = self.cfg["task"]["dynamic_commands"]
        self.cfg["agent"].update(actor_hidden=[16, 8], critic_hidden=[16], model_hidden=[16],
                                 horizon=4, model_horizon=3, model_updates=1, model_batch=8,
                                 policy_batch=8, wm_only_iters=0, critic_epochs=1, critic_minibatches=1)

    def test_snapshot(self):
        old = deepcopy(self.cfg)
        del old["task"]["dynamic_commands"]
        configure_dynamic_commands(old, None)
        self.assertNotIn("dynamic_commands", old["task"])
        validate(old)
        configure_dynamic_commands(old, True)
        validate(old)
        self.assertEqual(old["rewards"], self.cfg["rewards"])
        old["task"]["dynamic_commands"]["slew_rate"] = (0., 1.)
        with self.assertRaises(ValueError):
            validate(old)
        configure_dynamic_commands(old, False)
        validate(old)

    def test_cycle_and_partial_reset(self):
        self.dynamic.update(probability=1., abrupt_stop_probability=0.)
        c = torch.tensor([[0., 0., 0.], [.5, -.2, .6], [0., 0., 0.]])
        plan = DynamicCommands(c, self.dynamic, .02)
        plan.reset(torch.arange(3), torch.tensor([True, False, False]), c)
        trace, tags = [], []
        for _ in range(1000):
            plan.advance(c)
            trace.append(c.clone())
            tags.append(plan.phase.clone())
        x = torch.stack(trace)
        tag = torch.stack(tags)[:, 0]
        self.assertEqual(set(tag.tolist()), {STEADY, BRAKE, RECOVERY, ACCEL, DECEL, REVERSE})
        self.assertTrue((x[tag == RECOVERY, 0, 0] == 0.).all())
        self.assertGreaterEqual((tag == RECOVERY).sum(), 125)
        self.assertLess(x[:, 0, 0].min(), 0.)
        self.assertLessEqual(x[:, 0, 0].diff().abs().max(), .045001)
        torch.testing.assert_close(x[:, 1:], c[None, 1:].expand(1000, -1, -1))
        age = plan.age[0].clone()
        plan.reset(torch.tensor([1]), torch.tensor([True]), c)
        self.assertEqual(plan.age[0], age)
        self.assertTrue(plan.active[1])

    def test_brake_profile(self):
        cmd = torch.zeros(2, 3)
        d = DynamicCommands(cmd, self.dynamic, .02)
        d.brake_trial(cmd, torch.tensor([1., 1.]), torch.tensor([0., 1.5]), torch.tensor([1, 1]))
        d.advance(cmd)
        d.advance(cmd)
        torch.testing.assert_close(cmd[:, 0], torch.tensor([0., .97]))
        self.assertEqual(d.phase.tolist(), [BRAKE, BRAKE])
        d.advance(cmd)
        self.assertEqual(d.phase.tolist(), [RECOVERY, BRAKE])

    def test_loss_weights(self):
        errors = torch.tensor([1., 3., 6., 99.], requires_grad=True)
        tags = torch.tensor([STEADY, BRAKE, RECOVERY, BRAKE])
        loss, metrics = weighted_model_loss(errors, torch.tensor([True, True, True, False]), tags, 2.)
        loss.backward()
        torch.testing.assert_close(errors.grad, torch.tensor([.2, .4, .4, 0.]))
        self.assertAlmostEqual(float(metrics["model/brake_recovery_fraction"]), 2/3, places=6)

    def test_commands_do_not_cross_reset(self):
        runner = SuperMimicRunner(self.cfg, "cpu")
        state = torch.zeros(2, 238)
        state[:, 8] = -1.
        history = state[:, :45].repeat(1, 10)
        buf = ReplayBuffer(4, history, brake_weight=2.)
        for i in range(5):  # 首帧被覆盖，窗口跨越环形边界
            state[:, 0] = history[:, 0] = i
            target = state.clone()
            target[:, 0] = i + 1
            buf.add(history, state, torch.zeros(2, 12), target, torch.full((2,), i == 2),
                    phase=torch.full((2,), BRAKE))
        sample, commands = buf.sample_policy(8, 4)
        self.assertEqual(commands[:, 0, 0].tolist(), [2., 3., 3., 3.])
        _, traj, _ = imagine(runner.actor, runner.model, runner.critic, runner.reward, sample,
                             runner.agent, commands=commands)
        self.assertEqual([float(row[0][0, 0]) for row in traj], [1., 2., 3., 3.])
        metrics = runner.update(buf)
        self.assertEqual(metrics["training/policy_active"], 1.)
        self.assertTrue(torch.isfinite(torch.tensor(list(metrics.values()))).all())

    def test_phase_validation(self):
        runner = SuperMimicRunner(self.cfg, "cpu")
        states = torch.zeros(1, 4, 238)
        states[:, :, 8] = -1.
        states[0, 1, 45] = .7
        ids = torch.zeros(1, dtype=torch.long)
        done = torch.zeros(1, 3, dtype=torch.bool)
        bank = dict(version=VERSION, signature=signature(self.cfg), states=states,
                    actions=torch.zeros(1, 3, 12), valid=~done, terminated=done, truncated=done,
                    terrain=ids, source=ids, level=ids, terrain_names=["flat"], source_names=["test"],
                    phase=torch.tensor([[BRAKE, RECOVERY, RECOVERY]]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "brake.pt"
            torch.save(bank, path)
            metrics = WorldModelValidator(path, self.cfg).evaluate(runner.model, runner.reward)
            self.assertEqual(metrics["validation_phase/recovery/count"], 2)
            self.assertEqual(metrics["validation_phase/recovery_moving/count"], 1)
            bank["phase"][0, 0] = 255
            torch.save(bank, path)
            with self.assertRaises(ValueError):
                WorldModelValidator(path, self.cfg)
