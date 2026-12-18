"""按时间、环境排列的环形经验池。窗口可跨环形数组尾部，不可跨回合。"""
import torch

from ..contract import ACTIONS, CRITIC, FRAME
from ..tasks.obs_contract import LAST, SCAN


class ReplayBuffer:
    def __init__(self, capacity, history, real_targets=False, brake_weight=None):
        self.capacity, self.num_envs = capacity, len(history)
        self.size = self.cursor = 0
        shape = (capacity, self.num_envs)
        self.history = history.new_empty(*shape, history.shape[-1])
        self.state = history.new_empty(*shape, CRITIC)
        self.action = history.new_empty(*shape, ACTIONS)
        # 只存真正需要监督的字段和躯干正下方的净空。
        self.target = history.new_empty(*shape, 49)
        self.done = torch.empty(shape, dtype=torch.bool, device=history.device)
        self.valid = torch.empty_like(self.done)
        self.brake_weight = brake_weight
        self.phase = torch.empty_like(self.done, dtype=torch.uint8) if brake_weight is not None else None
        self.next_terrain = history.new_empty(*shape, 15) if real_targets else None
        self.terminated = torch.empty_like(self.done) if real_targets else None

    @torch.no_grad()
    def add(self, history, state, action, target, done, terminated=None, next_terrain=None, phase=None):
        i = self.cursor
        self.history[i].copy_(history)
        self.state[i].copy_(state)
        self.action[i].copy_(action)
        self.target[i, :, :48] = target[:, :48]
        self.target[i, :, 48] = target[:, SCAN][:, 93]
        self.done[i].copy_(done)
        if self.phase is not None:
            if phase is None:
                raise ValueError("动态回放需要步初阶段标签")
            self.phase[i].copy_(phase)
        self.valid[i] = (history.isfinite().all(1) & state.isfinite().all(1)
                         & action.isfinite().all(1) & self.target[i].isfinite().all(1))
        if self.next_terrain is not None:
            if terminated is None or next_terrain is None:
                raise ValueError("物理校准需要终止标记和复位前末帧地形")
            self.next_terrain[i].copy_(next_terrain)
            self.terminated[i].copy_(terminated)
            self.valid[i] &= next_terrain.isfinite().all(1)
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def _indices(self, batch, horizon):
        """终止转移本身可监督。它之后的帧一律屏蔽，异常帧也不得带入计算图。"""
        if not 0 < horizon <= self.size:
            raise ValueError("经验池内连续步数不足")
        device = self.state.device
        low = self.cursor - self.size
        start = torch.randint(low, self.cursor - horizon + 1, (batch,), device=device)
        env = torch.randint(self.num_envs, (batch,), device=device)
        t = (start + torch.arange(horizon, device=device)[:, None]) % self.capacity
        valid = self.valid[t, env].clone()
        valid[1:] &= ~self.done[t[:-1], env]
        mask = valid.int().cumprod(0).bool()
        return t, env, mask

    def sample_real(self, batch, horizon, *, motion=False):
        """物理窗口只用于 Critic。最后一次有效转移可能提前终止或超时。"""
        if self.next_terrain is None:
            raise ValueError("未开启物理回放校准")
        t, env, mask = self._indices(batch, horizon)
        last = (mask.sum(0) - 1).clamp_min(0)
        end = t[last, torch.arange(batch, device=t.device)]
        initial = torch.where(mask[0, :, None], self.state[t[0], env], 0.)
        terrain = torch.where(mask[0, :, None], self.next_terrain[end, env], 0.)
        before = torch.where(mask[..., None], self.state[t, env, :48], 0.)
        after = torch.where(mask[..., None], self.target[t, env], 0.)
        sample = (initial, before, after, terrain, self.terminated[end, env], mask)
        if not motion:
            return sample
        older = self.history[t, env, FRAME + LAST.start:FRAME + LAST.stop]
        local = self.next_terrain[t, env]
        return (*sample, torch.where(mask[..., None], older, 0.), torch.where(mask[..., None], local, 0.))

    def sample(self, batch, horizon, *, with_phase=False):
        t, env, mask = self._indices(batch, horizon)
        first = mask[0, :, None]
        state = torch.where(first, self.state[t[0], env], 0.)
        history = torch.where(first, self.history[t[0], env], 0.)
        actions = torch.where(mask[..., None], self.action[t, env], 0.)
        targets = torch.where(mask[..., None], self.target[t, env], 0.)
        sample = state, history, actions, targets, mask
        if with_phase:
            return sample, self.phase[t, env] if self.phase is not None else None
        return sample

    def sample_policy(self, batch, horizon):
        """动态任务只回放外生指令。遇到复位或无效帧时保持最后一条合法指令。"""
        if self.phase is None:
            return self.sample(batch, 1), None
        sample = self.sample(batch, min(horizon, self.size))
        _, _, _, targets, valid = sample
        last = (valid.sum(0) - 1).clamp_min(0)
        steps = torch.arange(horizon, device=valid.device)[:, None]
        index = torch.minimum(steps, last)
        commands = targets[index, torch.arange(batch, device=valid.device), :3]
        return sample, commands
