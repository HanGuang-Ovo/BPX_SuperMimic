"""参考实现使用的运行统计归一化，统计量只由训练端显式更新。"""
import torch
from torch import nn


class RunningNorm(nn.Module):
    """按总体方差合并批统计；前向固定当前统计量，不隐式更新。"""

    def __init__(self, dim, eps=1e-4, clip=10.0):
        super().__init__()
        self.eps = eps
        self.clip = clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self._samples_seen = 0.0

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._samples_seen = float(self.count)

    @torch.no_grad()
    def update(self, values, mask=None):
        if self._samples_seen >= 2e8:
            return
        values = values.detach().reshape(-1, values.shape[-1]).float()
        if mask is not None:
            mask = mask.reshape(-1).to(device=values.device, dtype=torch.bool)
            values = values[mask]
        if values.shape[0] == 0:
            return
        n = values.shape[0]
        self._samples_seen += n
        total = self.count + n
        batch_mean = values.mean(0)
        batch_var = values.var(0, unbiased=False)
        delta = batch_mean - self.mean
        self.var.copy_(
            (self.var * self.count + batch_var * n
             + delta.square() * self.count * n / total) / total
        )
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)

    def forward(self, values):
        scaled = (values - self.mean) / self.std()
        return scaled.clamp(-self.clip, self.clip)

    def unnormalize(self, values):
        return values * self.std() + self.mean
