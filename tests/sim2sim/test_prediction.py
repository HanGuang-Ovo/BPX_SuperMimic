"""检查预测姿态、独立历史、窗口虚影和 CLI；不需要模型权重或桌面。"""
from contextlib import nullcontext, redirect_stderr
import csv
import io
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from bpx_supermimic.sim2sim.cli import _parse_args
from bpx_supermimic.sim2sim.monitor import Monitor
from bpx_supermimic.sim2sim.prediction import Prediction, _orientation
from bpx_supermimic.sim2sim.robot import Robot


class StraightLine:
    def run(self, outputs, inputs):
        state, pose, history = (inputs[key] for key in ("state", "pose", "history"))
        np.testing.assert_array_equal(state[:, :45], history[:, :45])
        np.testing.assert_allclose(state[0, 51:], -.4, atol=1e-6)
        pose[0, 0] += .02
        state[0, 45] = 2.
        history[0, 46] = 10.
        return state, pose, history


class PredictionTest(unittest.TestCase):
    def test_options(self):
        args = _parse_args(["walk.onnx", "--prediction", "--prediction-steps", "12"])[1]
        self.assertTrue(args.viewer and args.prediction)
        self.assertEqual(args.prediction_steps, 12)
        self.assertFalse(_parse_args(["--no-viewer"])[1].prediction)
        for option in (["--prediction-alpha", "nan"], ["--prediction-steps", "0"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse_args(option)

    def test_gravity_and_heading(self):
        quat = np.array([.84, .15, -.18, .32])
        quat /= np.linalg.norm(quat)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, quat)
        r = rotation.reshape(3, 3)
        yaw = np.arctan2(r[1, 0], r[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        np.testing.assert_allclose(_orientation(-r[2], heading), quat, atol=1e-7)

    def test_rollout_does_not_change_robot(self):
        robot = Robot()
        robot.data.qpos[3:7] = np.array([1, 0, 0, 1]) / np.sqrt(2)
        mj.mj_forward(robot.model, robot.data)
        original = robot.data.qpos.copy()
        monitor = Monitor(SimpleNamespace(prediction=True), robot)
        stream = io.StringIO()
        forecast = Prediction(robot, StraightLine(), 8, .14, stream)
        monitor.prediction = forecast
        for controller in ("init", "policy"):
            for _ in range(4):
                monitor.sample([1., 0., 0.], None, None, "walk", controller)
            self.assertEqual(forecast.visible, controller == "policy")
        np.testing.assert_array_equal(robot.data.qpos, original)
        np.testing.assert_array_equal(robot.history, 0.)
        np.testing.assert_allclose(forecast.data.qpos[:3], [0., .16, .42], atol=1e-6)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(float(rows[0]["target_time"]), .16)
        self.assertAlmostEqual(float(rows[0]["vx"]), 1.)
        scene = mj.MjvScene(robot.model, maxgeom=128)
        scene.ngeom = 1
        scene.geoms[0].label = "keep"
        forecast.draw(SimpleNamespace(user_scn=scene, lock=nullcontext))
        self.assertEqual(scene.geoms[0].label, "keep")
        self.assertGreater(scene.ngeom, 1)
        for i in range(1, scene.ngeom):
            self.assertEqual(scene.geoms[i].type, mj.mjtGeom.mjGEOM_MESH)
            self.assertAlmostEqual(scene.geoms[i].rgba[3], .14)
            self.assertEqual(scene.geoms[i].category, mj.mjtCatBit.mjCAT_DECOR)
