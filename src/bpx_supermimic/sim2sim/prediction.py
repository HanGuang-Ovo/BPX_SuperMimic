"""从当前实测状态出发，使用独立的世界模型和策略历史推演未来姿态。"""
import csv
import hashlib

import mujoco as mj
import numpy as np

from ..contract import CRITIC, DEFAULT, FRAME, VEL_SCALE
from ..runtime.history import push
from ..runtime.observation import build_frame
from ..tasks.obs_contract import DQ, GRAVITY, GYRO, Q, SCAN, VELOCITY


# TerrainSampler 按 11 行横向、17 列纵向读取起点航向坐标系下的高度。
GRID = np.array([(x, y) for y in np.linspace(-.5, .5, 11) for x in np.linspace(-.8, .8, 17)])


def load_prediction(policy):
    import onnxruntime as ort

    path = policy.with_suffix(".world.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    expected = session.get_modelmeta().custom_metadata_map.get("policy_sha256")
    if expected != hashlib.sha256(policy.read_bytes()).hexdigest():
        raise RuntimeError(f"预测模型 {path} 与当前策略不匹配，请从同一断点重新导出")
    return session


def _yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _scan(robot, origin, heading):
    if robot.terrain == "flat":
        ground = robot._ground_hit(origin)[0]
    else:
        points = np.empty((len(GRID), 3))
        points[:, :2] = origin[:2] + GRID @ heading[:2, :2].T
        points[:, 2] = origin[2]
        ground = np.array([robot._ground_hit(p)[0] for p in points])
    return np.clip(origin[2] - ground - .5, -1., 1.) * 5.


def _orientation(gravity, heading):
    """重力给出旋转矩阵第三行，航向由世界模型另行积分。"""
    up = -gravity.astype(np.float64)
    up /= max(np.linalg.norm(up), 1e-9)
    lateral = np.array([0., up[2], -up[1]])
    if np.linalg.norm(lateral) < 1e-8:
        raise RuntimeError("预测姿态无法确定航向")
    lateral /= np.linalg.norm(lateral)
    rotation = heading @ np.stack((np.cross(lateral, up), lateral, up))
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, rotation.ravel())
    return quat


class Prediction:
    """每个策略周期重新预测一次。独立 MjData 仅用于计算显示所需的几何位姿。"""

    def __init__(self, robot, session, steps, alpha, stream=None):
        self.robot, self.session = robot, session
        self.steps = steps
        self.horizon = steps * robot.control["dt"] * robot.control["decimation"]
        self.rgba = (.06, .82, 1., alpha)
        self.data = mj.MjData(robot.model)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = 1  # 仅 BPX 外观网格
        self.perturb = mj.MjvPerturb()
        self.visible = False
        self.writer = csv.writer(stream) if stream is not None else None
        if self.writer:
            self.writer.writerow(["time", "target_time", "x", "y", "z", "qw", "qx", "qy", "qz",
                                  "vx", "vy", "vz", "wx", "wy", "wz",
                                  *(f"{key}_{j}" for key in ("q", "dq") for j in robot.joint_names)])

    def update(self, command):
        robot, ctrl = self.robot, self.robot.control
        origin = robot.data.qpos[:3].copy()
        rotation = robot.rotation()
        heading = _yaw_rotation(np.arctan2(rotation[1, 0], rotation[0, 0]))
        linear, angular = robot.base_velocity_body()
        state = np.zeros((1, CRITIC), dtype=np.float32)
        state[0, :FRAME] = build_frame(command, angular, -rotation[2], robot.data.qpos[robot.q],
                                       robot.data.qvel[robot.dq], robot.previous, ctrl)
        state[0, VELOCITY] = linear * VEL_SCALE
        state[0, SCAN] = _scan(robot, origin, heading)
        # 此时刚结束一整个控制周期，真实历史的最新帧仍是上一周期起点。
        history = push(robot.history.copy(), state[0, :FRAME])
        pose = np.zeros((1, 4), dtype=np.float32)
        for _ in range(self.steps):
            state, pose, history = self.session.run(
                None, {"state": state, "pose": pose, "history": history})
        if not np.isfinite(state).all() or not np.isfinite(pose).all():
            raise RuntimeError("预测状态出现非有限数值")
        qpos = self.data.qpos
        qpos[:3] = origin + heading @ pose[0, :3]
        qpos[3:7] = _orientation(state[0, GRAVITY], heading @ _yaw_rotation(pose[0, 3]))
        qpos[robot.q] = state[0, Q] + DEFAULT
        self.linear = state[0, VELOCITY] / VEL_SCALE
        self.angular = state[0, GYRO] / ctrl["gyro_scale"]
        mj.mj_fwdPosition(robot.model, self.data)
        self.visible = True
        if self.writer:
            t = robot.data.time
            self.writer.writerow([t, t + self.horizon, *qpos[:7], *self.linear, *self.angular,
                                  *qpos[robot.q], *(state[0, DQ] / ctrl["dq_scale"])])

    def draw(self, view):
        """在场地标签和拖动箭头之后追加网格，保留实际模型的材质。"""
        if not self.visible:
            return
        with view.lock():
            scene = view.user_scn
            first = scene.ngeom
            mj.mjv_addGeoms(self.robot.model, self.data, self.opt, self.perturb,
                            mj.mjtCatBit.mjCAT_DYNAMIC, scene)
            for i in range(first, scene.ngeom):
                geom = scene.geoms[i]
                geom.rgba[:] = self.rgba
                geom.transparent = 1
                geom.matid = -1
                geom.emission = .22
                geom.category = mj.mjtCatBit.mjCAT_DECOR
                geom.objtype = mj.mjtObj.mjOBJ_UNKNOWN
                geom.objid = -1
