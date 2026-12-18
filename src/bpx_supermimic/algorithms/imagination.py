"""短时可微轨迹。世界模型和目标价值网络固定权重，保留对输入的导数。"""
from contextlib import contextmanager

import torch

from ..contract import FRAME
from ..storage.history_buffer import push
from ..tasks.obs_contract import LAST


@contextmanager
def frozen(network):
    flags = [p.requires_grad for p in network.parameters()]
    network.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, flag in zip(network.parameters(), flags):
            parameter.requires_grad_(flag)


def imagine(actor, model, target, reward_fn, sample, agent, metrics=None, *, commands=None):
    state, history, actions, _, mask = sample
    pose = state.new_zeros(len(state), 4)
    terrain = model.terrain(state, pose)
    discount = mask[0].float()
    objective = 0.
    trajectory = []
    motion = getattr(reward_fn, "motion", None) is not None
    energy = getattr(reward_fn, "energy", None) is not None
    totals = {}
    total_weight = 0.
    older_action = None
    # 最新帧的 LAST 是 a[t-1]，第二帧的 LAST 是 a[t-2]。复位历史已补零。
    if motion:
        older_action = history[:, FRAME + LAST.start:FRAME + LAST.stop]
    with frozen(model):
        for step in range(agent["horizon"]):
            action = actor(history)
            new, pose, new_terrain = model(state, action, pose, terrain)
            if motion or energy:
                parts = {} if metrics is not None else None
                reward, alive = reward_fn(state, new, new_terrain, older_action=older_action,
                                          contributions=parts)
                if motion:
                    older_action = state[:, LAST]
                if parts is not None:
                    if energy:
                        total_weight = total_weight + discount.detach().sum()
                    for name, value in parts.items():
                        totals[name] = totals.get(name, 0.) + discount.detach() * value
            else:
                reward, alive = reward_fn(state, new, new_terrain)
            if step == 0:
                reward = reward - agent["trust_penalty"] * (action - actions[0]).square().mean(1)
            objective = objective + discount * reward
            continuation = agent["gamma"] * alive
            # Critic 的监督数据要断开梯度，不能让它再次修改 Actor。
            trajectory.append((state[:, :48].detach(), terrain.detach(), reward.detach(),
                               continuation.detach(), discount.detach()))
            discount = discount * continuation
            if commands is not None:
                # 动作用本步指令评分后才切到下一条。Actor 只能看到已经到达的指令。
                new = torch.cat((commands[step], new[:, 3:]), dim=1)
            frame = new[:, :FRAME]
            noise = getattr(reward_fn, "frame_noise", None)
            if noise is not None:
                frame = frame + (2 * torch.rand_like(frame) - 1) * noise
            history = push(history, frame)
            state, terrain = new, new_terrain
        tail = target(state, terrain)
        objective = objective + discount * tail
    count = mask[0].sum().clamp_min(1)
    if metrics is not None:
        energy_keys = {"bonus", "power_w", "budget_w"}
        if energy:
            # 回报按起点数归一化。瓦特值按有效步的折扣权重取平均，不能跨步相加。
            metrics["energy/return"] = totals["bonus"].sum() / count
            for key in ("power_w", "budget_w"):
                metrics[f"energy/{key}"] = totals[key].sum() / total_weight.clamp_min(1.e-8)
        for key, value in totals.items():
            if key not in energy_keys:
                metrics[f"motion/{key}"] = value.sum() / count
    return -objective.sum() / count, trajectory, tail.detach()
