"""Actor 直接最大化想象回报。Critic 拟合 λ 回报，目标网络缓慢跟随。"""
import torch
from torch.nn import functional as F

from .imagination import frozen, imagine
from .real_value import real_value_targets
from .wm_learner import optimize


@torch.no_grad()
def lambda_returns(rewards, continuation, values, tail, mix):
    result = []
    future = tail
    for i in reversed(range(len(rewards))):
        bootstrap = tail if i == len(rewards) - 1 else values[i + 1]
        future = rewards[i] + continuation[i] * ((1 - mix) * bootstrap + mix * future)
        result.append(future)
    return torch.stack(result[::-1])


def improve(actor, critic, model, target, reward_fn, buffer, optimizers, agent):
    sample, commands = buffer.sample_policy(agent["policy_batch"], agent["horizon"])
    if getattr(critic, "input_norm", None) is not None:
        state = sample[0]
        terrain = model.terrain(state, state.new_zeros(len(state), 4))
        critic.input_norm.update(torch.cat((state[:, :48], terrain), dim=1))
    value_net = target if agent.get("use_target_critic", True) else critic
    reward_metrics = {}
    with frozen(value_net):
        loss, trajectory, tail = imagine(actor, model, value_net, reward_fn, sample, agent,
                                         reward_metrics, commands=commands)
    norm = optimize(loss, actor, optimizers["actor"], agent["grad_clip"])
    states, terrain, rewards, continuation, weights = [torch.stack(x) for x in zip(*trajectory)]
    inputs = states.flatten(0, 1), terrain.flatten(0, 1)
    with torch.no_grad():
        values = value_net(*inputs).view_as(rewards)
        returns = lambda_returns(rewards, continuation, values, tail, agent["td_lambda"])
    short = (weights * rewards).sum() / weights[0].sum().clamp_min(1)
    metrics = {"policy/return": -loss.detach(), "policy/grad": norm,
               "policy/short_return": short, "policy/tail_return": -loss.detach() - short}
    metrics.update(reward_metrics)
    real_weight = agent.get("real_critic_weight", 0.)
    real = None
    if real_weight:
        window = buffer.sample_real(agent.get("real_critic_batch", 512), agent.get("real_critic_window", 32),
                                    motion=getattr(reward_fn, "motion", None) is not None)
        real = real_value_targets(window, model, value_net, reward_fn, agent["gamma"])
    metrics.update(fit_critic(critic, inputs, returns.flatten(), weights.flatten(),
                              optimizers["critic"], agent, real))
    with torch.no_grad():
        for slow, current in zip(target.parameters(), critic.parameters()):
            slow.lerp_(current, agent["target_tau"])
    return metrics


def fit_critic(critic, inputs, returns, weights, optimizer, agent, real):
    """固定本次 λ 目标，打乱后分批拟合。旧断点默认仍只做一次全批更新。"""
    batches = min(agent.get("critic_minibatches", 1), len(returns))
    epochs = agent.get("critic_epochs", 1)
    stats = {}
    if real is not None:
        states, terrain, targets, valid, terminal = real
        with torch.no_grad():
            delta = critic(states, terrain) - targets
            count = valid.sum().clamp_min(1)
            stats["critic/real_bias"] = (delta * valid).sum() / count
            stats["critic/real_mae"] = (delta.abs() * valid).sum() / count
            stats["critic/real_terminal_fraction"] = (terminal & valid).sum() / count

    def chunks(size):
        if batches == 1:
            return [slice(None)]
        return torch.randperm(size, device=returns.device).tensor_split(batches)

    total = 0.
    for _ in range(epochs):
        real_ids = chunks(len(targets)) if real is not None else None
        for i, ids in enumerate(chunks(len(returns))):
            prediction = critic(inputs[0][ids], inputs[1][ids])
            error = F.smooth_l1_loss(prediction, returns[ids], reduction="none")
            value_loss = (error * weights[ids]).sum() / weights[ids].sum().clamp_min(1)
            if real is not None:
                idx = real_ids[i]
                pred = critic(states[idx], terrain[idx])
                error = F.smooth_l1_loss(pred, targets[idx], reduction="none")
                auxiliary = (error * valid[idx]).sum() / valid[idx].sum().clamp_min(1)
                value_loss = value_loss + agent["real_critic_weight"] * auxiliary
            optimize(value_loss, critic, optimizer, agent["grad_clip"])
            total = total + value_loss.detach()
    stats["critic/loss"] = total / (epochs * batches)
    return stats
