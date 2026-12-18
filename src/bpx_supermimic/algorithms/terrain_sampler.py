"""在起点的 11×17 局部高度图上，沿想象的位移和偏航做可微双线性查询。"""
import torch
from torch import nn
from torch.nn import functional as F

from ..tasks.obs_contract import SCAN


class TerrainSampler(nn.Module):
    def __init__(self):
        super().__init__()
        # 5 个前后位置 × 3 个横向位置。第 7 号点在躯干正下方。
        points = [(x, y) for x in (-0.4, -0.24, 0., 0.24, 0.4) for y in (-0.17, 0., 0.17)]
        self.register_buffer("points", torch.tensor(points))

    def forward(self, state, pose):
        dx, dy, dz, yaw = pose.split(1, dim=-1)
        x, y = self.points.unbind(-1)
        c, s = yaw.cos(), yaw.sin()
        grid = torch.stack(((dx + c*x - s*y) / 0.8, (dy + s*x + c*y) / 0.5), dim=-1)
        field = state[:, SCAN].reshape(-1, 1, 11, 17)
        heights = F.grid_sample(field, grid[:, None], padding_mode="border", align_corners=True)
        return heights[:, 0, 0] + 5.0 * dz
