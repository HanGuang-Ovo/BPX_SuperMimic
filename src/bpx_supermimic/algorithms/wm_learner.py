"""多步开环拟合。只在窗口开头读取完整状态，后续输入记录的实际动作。"""
import torch
from torch.nn import functional as F

from ..tasks.obs_contract import VELOCITY


def optimize(loss, network, optimizer, clip):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(network.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm.detach()


def step_error(model, state, terrain, truth, height):
    """训练、验证共用相同的动力学误差和中心高度误差。"""
    diff = state[:, :48] - truth[:, :48]
    residual = torch.cat((diff[:, 3:33], diff[:, VELOCITY]), dim=1)
    height_error = terrain[:, 7:8] - height
    if getattr(model, "out_norm", None) is not None:
        # 归一化 MSE，误差下限按物理量换算到观测单位。
        scale = torch.maximum(model.out_norm.std(), model.error_floor)
        error = torch.cat((residual / scale, height_error / 0.025), dim=1)
        return error.square().mean(1)
    residual = residual / model.scale
    # 高度误差除以 5 后为米，按 5 cm 归一。
    error = torch.cat((residual, height_error / 0.25), dim=1)
    return F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(1)


def window_errors(model, sample):
    state, _, actions, targets, valid = sample
    pose = state.new_zeros(len(state), 4)
    terrain = model.terrain(state, pose)
    errors = []
    for action, truth in zip(actions, targets):
        state, pose, terrain = model(state, action, pose, terrain)
        errors.append(step_error(model, state, terrain, truth, truth[:, 48:49]))
    return torch.stack(errors).masked_fill(~valid, 0.)


def model_loss(model, sample):
    return window_errors(model, sample).sum() / sample[-1].sum().clamp_min(1)


def fit_model(model, buffer, optimizer, agent):
    sample = buffer.sample(agent["model_batch"], agent["model_horizon"])
    state, _, actions, targets, valid = sample
    if getattr(model, "norm_io", False):
        terrain = model.terrain(state, state.new_zeros(len(state), 4))
        model.update_norm(state, actions[0], terrain, targets[0], valid[0])
    errors = window_errors(model, sample)
    loss = errors.sum() / valid.sum().clamp_min(1)
    norm = optimize(loss, model, optimizer, agent["grad_clip"])
    last = errors[-1].detach().sum() / valid[-1].sum().clamp_min(1)
    return {"model/loss": loss.detach(), "model/grad": norm, "model/last_error": last,
            "model/last_valid": valid[-1].float().mean()}
