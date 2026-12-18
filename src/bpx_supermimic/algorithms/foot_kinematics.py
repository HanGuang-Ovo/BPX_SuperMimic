"""BPX 的可微正运动学。足端取 toe_link 原点，足序 FL、FR、HL、HR。"""
import torch
from torch import nn
from torch.nn import functional as F

from ..contract import DEFAULT, VEL_SCALE
from ..tasks.obs_contract import DQ, GRAVITY, GYRO, Q, VELOCITY


class FootKinematics(nn.Module):
    """根据 MJCF 的 X-Y-Y 关节轴计算足端相对位置与对地速度，均以去偏航坐标表示。"""

    def __init__(self, control):
        super().__init__()
        self.dq_scale = control["dq_scale"]
        self.gyro_scale = control["gyro_scale"]
        self.register_buffer("default", torch.tensor(DEFAULT))
        self.register_buffer("hip_x", torch.tensor([.2386, .2386, -.2386, -.2386]))
        self.register_buffer("side", torch.tensor([1., -1., 1., -1.]))
        self.register_buffer("com", torch.tensor([.0151448, .0033341, -.0031076]))

    def forward(self, state):
        roll, pitch, knee = (state[:, Q] + self.default).chunk(3, dim=1)
        dr, dp, dk = (state[:, DQ] / self.dq_scale).chunk(3, dim=1)
        # 绕髋俯仰轴转动的大腿、小腿向量。膝关节角相对大腿。
        shank = pitch + knee
        x1, z1 = -.23 * pitch.sin(), -.23 * pitch.cos()
        x2, z2 = -.2315648 * shank.sin(), -.2315648 * shank.cos()
        dx = z1 * dp + z2 * (dp + dk)
        dz = -x1 * dp - x2 * (dp + dk)
        c, s = roll.cos(), roll.sin()
        y = .11522 * self.side * c - (z1 + z2) * s
        z = .11522 * self.side * s + (z1 + z2) * c
        pos = torch.stack((self.hip_x + x1 + x2, .056 * self.side + y, z), dim=-1)
        relative = torch.stack((dx, -z * dr - s * dz, y * dr + c * dz), dim=-1)
        # 观测给出躯干质心速度。旋转速度的力臂也要从质心量起。
        omega = state[:, None, GYRO] / self.gyro_scale
        velocity = state[:, None, VELOCITY] / VEL_SCALE + relative
        velocity = velocity + torch.linalg.cross(omega, pos - self.com)
        up = -state[:, GRAVITY]
        lateral = F.normalize(torch.stack((torch.zeros_like(up[:, 0]), up[:, 2], -up[:, 1]), 1),
                              dim=1, eps=1.e-6)
        axes = torch.stack((torch.linalg.cross(lateral, up), lateral, up), dim=2)
        return pos @ axes, velocity @ axes


def foot_height(position, terrain):
    """在 TerrainSampler 的 5×3 非均匀网格中插值，边界外使用最近边缘。"""
    x, y, z = position.unbind(-1)
    # 行坐标 -0.40、-0.24、0、0.24、0.40 分别对应 -1、-0.5、0、0.5、1。
    row = (x / .24 + F.relu(x - .24) * (1 / .16 - 1 / .24)
           - F.relu(-x - .24) * (1 / .16 - 1 / .24)) * .5
    grid = torch.stack((y / .17, row), dim=-1)
    scan = F.grid_sample(terrain.reshape(-1, 1, 5, 3), grid[:, None],
                         padding_mode="border", align_corners=True)
    return z + .5 + scan[:, 0, 0] / 5.
