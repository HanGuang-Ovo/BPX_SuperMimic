"""Actor 只读带噪历史和速度指令。价值网络另看真实速度与局部地形。"""
import torch
from torch import nn

from ..contract import ACTIONS, FRAME
from ..tasks.obs_contract import COMMAND, LAST
from .norm import RunningNorm


def mlp(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class Actor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        a = cfg["agent"]
        self.input_dim = FRAME * a["history_length"]
        self.command_encoder = mlp(3, (32,), 16)
        self.history_encoder = mlp(self.input_dim, a["actor_hidden"][:-1], 64)
        self.decoder = mlp(80, a["actor_hidden"][-1:], ACTIONS)
        self.bound = a["action_bound"]
        self.memory = a.get("action_memory", 0.0)
        self.bound_features = a.get("bound_features", False)
        self.obs_norm = RunningNorm(FRAME) if a.get("obs_normalize", False) else None
        # 接近站姿开始探索，避免随机网络初始输出过大。
        nn.init.uniform_(self.decoder[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, history):
        if self.obs_norm is not None:
            history = self.obs_norm(history.reshape(-1, FRAME)).reshape(history.shape)
        command = self.command_encoder(history[:, COMMAND])
        context = self.history_encoder(history)
        features = torch.cat((command, context), dim=-1)
        # 限制历史动作反馈放大编码值，保留旧断点原始的前向计算。
        if self.bound_features:
            features = torch.tanh(features)
        raw = self.bound * torch.tanh(self.decoder(features))
        return self.memory * history[:, LAST] + (1. - self.memory) * raw


class Critic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.value = mlp(48 + 15, cfg["agent"]["critic_hidden"], 1)
        self.input_norm = RunningNorm(48 + 15) if cfg["agent"].get("critic_normalize", False) else None

    def forward(self, state, terrain):
        inputs = torch.cat((state[:, :48], terrain), dim=1)
        if self.input_norm is not None:
            inputs = self.input_norm(inputs)
        return self.value(inputs).squeeze(-1)
