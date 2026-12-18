"""使用训练回放中的物理状态估计多步价值。验证集永远不进入此路径。"""
import torch


@torch.no_grad()
def real_value_targets(sample, model, target, reward_fn, gamma):
    initial, before, after, final_terrain, terminated, mask = sample[:6]
    horizon, batch = mask.shape
    # 沿用想象奖励的单位与软存活率。用当前步的指令评分，下一步指令供尾值使用。
    current = before.flatten(0, 1)
    following = after.flatten(0, 1)
    scoring = torch.cat((current[:, :3], following[:, 3:48]), 1)
    if getattr(reward_fn, "motion", None) is not None:
        older, local = sample[6:]
        reward, alive = reward_fn(current, scoring, local.flatten(0, 1), older_action=older.flatten(0, 1))
    else:
        reward, alive = reward_fn(current, scoring, following[:, 48:49].expand(-1, 15))
    reward = reward.reshape_as(mask).masked_fill(~mask, 0.)
    continuation = (gamma * alive.reshape_as(mask)).masked_fill(~mask, 1.)
    discounts = torch.cat((torch.ones_like(continuation[:1]), continuation.cumprod(0)))
    last = (mask.sum(0) - 1).clamp_min(0)
    final = after[last, torch.arange(batch, device=mask.device), :48]
    # 真终止不自举。超时和普通窗口截断使用复位前物理末帧。
    tail = target(final, final_terrain).masked_fill(terminated | ~mask[0], 0.)
    returns = (reward * discounts[:horizon]).sum(0) + discounts[-1] * tail
    terrain = model.terrain(initial, initial.new_zeros(batch, 4))
    return initial[:, :48], terrain, returns, mask[0], terminated
