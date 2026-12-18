"""最新帧在前。使用非原地运算，保留想象轨迹的计算图。"""
import torch

from ..contract import FRAME


def push(history, frame, done=None):
    past = history[:, :-FRAME]
    if done is not None:
        past = past.masked_fill(done[:, None], 0)
    return torch.cat((frame, past), dim=1)
