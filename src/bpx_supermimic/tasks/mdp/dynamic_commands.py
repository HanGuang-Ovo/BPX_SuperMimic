"""并行平地变速序列。仅操作张量，部署端不依赖此模块。"""
import torch


STEADY, BRAKE, RECOVERY, ACCEL, DECEL, REVERSE = range(6)
PHASE_NAMES = ("steady", "brake", "recovery", "accel", "decel", "reverse")


class DynamicCommands:
    """巡航 → 制动并站稳 → 低速起步 → 加速 → 减速 → 反向 → 再巡航。"""

    def __init__(self, command, cfg, dt):
        self.cfg, self.dt = cfg, dt
        self.active = torch.zeros(len(command), device=command.device, dtype=torch.bool)
        self.phase = torch.zeros_like(self.active, dtype=torch.long)
        self.age = torch.zeros_like(self.phase)
        self.targets = command.new_zeros(len(command), 6)
        self.rates = torch.zeros_like(self.targets)
        self.ends = torch.ones_like(self.targets, dtype=torch.long)
        self.labels = self.phase.new_tensor([REVERSE, BRAKE, ACCEL, ACCEL, DECEL, REVERSE])

    def reset(self, ids, eligible, command):
        cfg = self.cfg
        selected = eligible & (torch.rand(len(ids), device=ids.device) < cfg["probability"])
        self.active[ids] = selected
        self.age[ids] = 0
        self.phase[ids] = STEADY
        ids = ids[selected]
        if not len(ids):
            return
        targets = command.new_zeros(len(ids), 6)
        targets[:, 0].uniform_(*cfg["cruise_vx"])
        targets[:, 3].uniform_(*cfg["cruise_vx"])
        targets[:, 2] = targets[:, 3] * torch.empty_like(targets[:, 0]).uniform_(.25, .65)
        targets[:, 4] = targets[:, 3] * torch.empty_like(targets[:, 0]).uniform_(.25, .65)
        targets[:, 5].uniform_(*cfg["reverse_speed"]).neg_()
        rates = torch.empty_like(targets).uniform_(*cfg["slew_rate"]) * self.dt
        abrupt = torch.rand(len(ids), device=ids.device) < cfg["abrupt_stop_probability"]
        rates[:, 1] = torch.where(abrupt, targets[:, 0], rates[:, 1])
        # 每段都在到达目标后再计保持时间，慢刹车不会吃掉恢复阶段。
        hold = torch.empty_like(targets).uniform_(.6, 1.4)
        hold[:, 0].uniform_(*cfg["cruise_s"])
        hold[:, 1] = cfg["recovery_s"]
        ramp = ((targets - targets.roll(1, 1)).abs() / rates).ceil().long()
        self.ends[ids] = (ramp + (hold / self.dt).ceil().long()).cumsum(1)
        self.age[ids] = ramp[:, 0]  # 初次出生直接给巡航指令，后续从反向平滑过渡
        self.targets[ids], self.rates[ids] = targets, rates
        command[ids] = 0.
        command[ids, 0] = targets[:, 0]

    def brake_trial(self, command, speeds, rates, release):
        """独立验证时锁定一次松杆。release 为步数，rates=0 表示一步归零。"""
        self.active.fill_(True)
        self.age.zero_()
        self.phase.zero_()
        self.targets.zero_()
        self.targets[:, 0] = speeds
        self.rates[:, 1] = torch.where(rates == 0, speeds, rates * self.dt)
        self.ends.fill_(torch.iinfo(torch.long).max)
        self.ends[:, 0] = release
        command.zero_()
        command[:, 0] = speeds

    def advance(self, command):
        stage = (self.age[:, None] >= self.ends).sum(1, keepdim=True)
        target = self.targets.gather(1, stage).squeeze(1)
        rate = self.rates.gather(1, stage).squeeze(1)
        vx = command[:, 0]
        diff = target - vx
        changing = diff.abs() > 1.e-6
        updated = torch.where(diff.abs() <= rate + 1.e-6, target, vx + diff.sign() * rate)
        vx.copy_(torch.where(self.active, updated, vx))
        tag = torch.where(changing, self.labels[stage[:, 0]], STEADY)
        tag = torch.where((target == 0.) & ~changing, RECOVERY, tag)
        self.phase = torch.where(self.active, tag, STEADY)
        self.age = (self.age + 1) % self.ends[:, -1]
