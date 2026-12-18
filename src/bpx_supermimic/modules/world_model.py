"""学习一步残差。指令、上一动作和地形用已知规则更新，网络只拟合动力学。"""
import torch
from torch import nn
from torch.nn import functional as F

from ..algorithms.terrain_sampler import TerrainSampler
from ..contract import VEL_SCALE
from ..tasks.obs_contract import COMMAND, FORCE, GRAVITY, GYRO, SCAN, VELOCITY
from .actor_critic import mlp
from .norm import RunningNorm


class WorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ctrl = cfg["control"]
        self.dt = ctrl["dt"] * ctrl["decimation"]
        self.gyro_scale = ctrl["gyro_scale"]
        self.dq_scale = ctrl["dq_scale"]
        self.kinematic_prior = cfg["agent"].get("kinematic_prior", False)
        self.norm_io = bool(cfg["agent"].get("wm_normalize", False))
        self.terrain = TerrainSampler()
        # 角速度、重力、关节位置/速度、上一动作、线速度、外力、地形、新动作。
        self.dynamics = mlp(45 + 3 + 15 + 12, cfg["agent"]["model_hidden"], 33)
        if self.norm_io:
            self.in_norm = RunningNorm(45 + 3 + 15 + 12, eps=1e-2)
            self.out_norm = RunningNorm(33)
            floor = ([0.05 * ctrl["gyro_scale"]] * 3 + [0.005] * 3
                     + [0.003] * 12 + [0.05 * ctrl["dq_scale"]] * 12
                     + [0.02 * VEL_SCALE] * 3)
            self.register_buffer("error_floor", torch.tensor(floor))
            nn.init.zeros_(self.dynamics[-1].weight)
            nn.init.zeros_(self.dynamics[-1].bias)
        scales = [0.12]*3 + [0.03]*3 + [0.05]*12 + [0.18]*12 + [0.25]*3
        self.register_buffer("scale", torch.tensor(scales))

    def features(self, state, action, terrain):
        return torch.cat((state[:, 3:48], state[:, FORCE] / 30., terrain, action), dim=1)

    @torch.no_grad()
    def update_norm(self, state, action, terrain, truth, mask=None):
        """用真实转移更新输入和残差输出统计；旧断点不启用归一化。"""
        if not self.norm_io:
            return None
        features = self.features(state, action, terrain)
        target = torch.cat((truth[:, 3:33] - state[:, 3:33],
                            truth[:, VELOCITY] - state[:, VELOCITY]), dim=1)
        if mask is not None:
            features = features[mask]
            target = target[mask]
        self.in_norm.update(features)
        self.out_norm.update(target)
        return None

    def advance_pose(self, state, pose):
        """将机体系速度投影到以起点航向为基准的局部坐标。"""
        up = -state[:, GRAVITY]
        lateral = F.normalize(torch.stack((torch.zeros_like(up[:, 0]), up[:, 2], -up[:, 1]), 1), dim=1)
        forward = torch.linalg.cross(lateral, up)
        velocity = state[:, VELOCITY] / VEL_SCALE
        vx, vy, vz = [(velocity * axis).sum(1) for axis in (forward, lateral, up)]
        yaw = pose[:, 3]
        wz = (state[:, GYRO] * up).sum(1) / self.gyro_scale
        return pose + self.dt * torch.stack((yaw.cos()*vx - yaw.sin()*vy,
                                             yaw.sin()*vx + yaw.cos()*vy, vz, wz), 1)

    def forward(self, state, action, pose, terrain):
        features = self.features(state, action, terrain)
        if self.norm_io:
            delta = self.out_norm.unnormalize(self.dynamics(self.in_norm(features)))
            prop = state[:, 3:33] + delta[:, :30]
            gravity = F.normalize(prop[:, 3:6], dim=1)
            q = prop[:, 6:18]
            velocity = state[:, VELOCITY] + delta[:, 30:]
            gyro = prop[:, :3]
            dq = prop[:, 18:30]
        else:
            delta = self.dynamics(features) * self.scale
            prop = state[:, 3:33] + delta[:, :30]
            if self.kinematic_prior:
                # q(t+dt) ≈ q(t) + dt × 平均关节速度。姿态满足 dg/dt = g × ω。
                omega = (state[:, GYRO] + prop[:, :3]) / (2 * self.gyro_scale)
                rotation = torch.linalg.cross(state[:, GRAVITY], omega)
                gravity = state[:, GRAVITY] + self.dt * rotation + 0.1 * delta[:, 3:6]
                mean_dq = (state[:, 21:33] + prop[:, 18:30]) / (2 * self.dq_scale)
                q = state[:, 9:21] + self.dt * mean_dq + 0.2 * delta[:, 6:18]
            else:
                gravity, q = prop[:, 3:6], prop[:, 6:18]
            gravity = F.normalize(gravity, dim=1)
            velocity = state[:, VELOCITY] + delta[:, 30:]
            gyro, dq = prop[:, :3], prop[:, 18:30]
        # 脉冲只维持一步，未来外力未知。高度图固定在起点，由预测位姿重新查询。
        new = torch.cat((state[:, COMMAND], gyro, gravity, q, dq, action,
                         velocity, torch.zeros_like(state[:, FORCE]), state[:, SCAN]), dim=1)
        pose = self.advance_pose(new, pose)
        return new, pose, self.terrain(new, pose)
