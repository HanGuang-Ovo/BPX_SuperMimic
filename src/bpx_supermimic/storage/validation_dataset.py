"""独立物理轨迹，按 [窗口, 时间, 特征] 保存。复位帧只能用作下一窗口的起点。"""
from pathlib import Path

import torch

from ..contract import ACTIONS, CRITIC, DEFAULT, FORMAT, JOINTS, VEL_SCALE
from ..tasks.obs_contract import FORCE

VERSION = "bpx-wm-validation-v1"


def signature(cfg):
    return dict(format=FORMAT, control=cfg["control"], joints=JOINTS,
                default=DEFAULT, vel_scale=VEL_SCALE)


@torch.no_grad()
def record_window(vec, policy, length):
    """记录终止转移本身，并屏蔽窗口内其后所有转移。"""
    states = [vec.state]
    actions, terminated, truncated, valid = [], [], [], []
    active = vec.state.isfinite().all(1)
    for _ in range(length):
        action = policy(vec.history)
        target, done, _, term = vec.step(action)
        active = active & action.isfinite().all(1) & target.isfinite().all(1)
        valid.append(active)
        actions.append(torch.where(active[:, None], action, 0.))
        states.append(torch.where(active[:, None], target, 0.))
        terminated.append(active & term)
        truncated.append(active & done & ~term)
        active = active & ~done
    states[0] = torch.where(valid[0][:, None], states[0], 0.)
    return {key: torch.stack(rows, dim=1).cpu() for key, rows in
            dict(states=states, actions=actions, terminated=terminated,
                 truncated=truncated, valid=valid).items()}


def load_windows(path, cfg):
    bank = torch.load(Path(path), map_location="cpu", weights_only=True)
    if bank["version"] != VERSION or bank["signature"] != signature(cfg):
        raise ValueError("验证集版本、控制参数或关节顺序与模型不兼容")
    valid = bank["valid"]
    n, length = valid.shape
    if n < 1 or length < 1 or valid.dtype != torch.bool or not valid[:, 0].any():
        raise ValueError("验证集没有有效轨迹")
    for key, shape, dtype in (
        ("states", (n, length + 1, CRITIC), torch.float32),
        ("actions", (n, length, ACTIONS), torch.float32),
        ("terminated", (n, length), torch.bool), ("truncated", (n, length), torch.bool),
        ("level", (n,), torch.long), ("source", (n,), torch.long), ("terrain", (n,), torch.long)
    ):
        x = bank[key]
        if x.shape != shape or x.dtype != dtype or not x.isfinite().all():
            raise ValueError(f"验证集字段错误 {key}")
    for key in ("terrain", "source"):
        if bank[key].min() < 0 or bank[key].max() >= len(bank[key + "_names"]):
            raise ValueError(f"验证集分组错误 {key}")
    done = bank["terminated"] | bank["truncated"]
    if "phase" in bank:
        from ..tasks.mdp.dynamic_commands import PHASE_NAMES
        phase = bank["phase"]
        if (phase.shape != valid.shape or phase.dtype != torch.long
                or phase.min() < 0 or phase.max() >= len(PHASE_NAMES)):
            raise ValueError("验证集阶段标签无效")
    if (valid[:, 1:] & (~valid | done)[:, :-1]).any() or (done & ~valid).any():
        raise ValueError("验证集跨越了复位或无效帧")
    # 预测器已知起点外力，后续注入的脉冲对开环预测器未知。
    bank["pulse"] = (bank["states"][:, 1:-1, FORCE].ne(0).any(-1) & valid[:, 1:]).any(1)
    return bank
