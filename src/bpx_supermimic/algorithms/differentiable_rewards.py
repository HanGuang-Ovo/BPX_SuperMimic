"""想象过程中实际优化的连续目标。离散触地、碰撞等由物理环境另行统计。"""
import torch
from torch import nn

from ..contract import FRAME, VEL_SCALE
from ..runtime.joints import LIMIT_HIGH, LIMIT_LOW
from ..tasks.flat_failure import flat_tilt_enabled, upright_threshold
from ..tasks.obs_contract import COMMAND, GYRO, GRAVITY, Q, DQ, LAST, VELOCITY
from .foot_kinematics import FootKinematics, foot_height


class TrackingReward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ctrl = cfg["control"]
        self.register_buffer("cmd_scale", torch.tensor(self.ctrl["cmd_scale"]))
        self.weights = cfg["rewards"]["weights"]
        self.params = cfg["rewards"]["params"]
        self.action_penalty = cfg["agent"].get("action_penalty", 0.)
        self.posture = cfg["agent"].get("posture_penalty", 0.)
        self.standing_posture = cfg["agent"].get("standing_posture_penalty", 0.)
        self.bonus = cfg["agent"]["survival_bonus"]
        # 新实验奖励按参考实现乘策略步长并使用对齐权重；旧断点保留原公式。
        self.dt_scale = bool(cfg["rewards"].get("dt_scale", False))
        self.dt = self.ctrl["dt"] * self.ctrl["decimation"]
        self.energy = cfg["agent"].get("adaptive_energy")
        self.motion = cfg["agent"].get("motion_penalties")
        if self.motion is not None:
            self.feet = FootKinematics(self.ctrl)
        aligned = flat_tilt_enabled(cfg)
        task = cfg["task"]
        self.min_upright = upright_threshold(task["tilt_limit"]) if aligned else 0.55
        self.inv_tilt_width = 1.0 / task.get("flat_tilt_softness", 0.02) if aligned else 18.0
        if self.dt_scale:
            low, high = torch.tensor(LIMIT_LOW), torch.tensor(LIMIT_HIGH)
            mid, half = (low + high) / 2, (high - low) / 2
            self.register_buffer("soft_low", mid - 0.9 * half)
            self.register_buffer("soft_high", mid + 0.9 * half)
            if cfg["agent"].get("imagine_obs_noise", False):
                rand = cfg["randomization"]
                amp = torch.zeros(FRAME)
                amp[3:6] = rand.get("gyro_noise", 0.) * self.ctrl["gyro_scale"]
                amp[6:9] = rand.get("gravity_noise", 0.)
                amp[9:21] = rand.get("q_noise", 0.01)
                amp[21:33] = rand.get("dq_noise", 0.) * self.ctrl["dq_scale"]
                self.register_buffer("frame_noise", amp)

    def _tracking(self, cmd, key, error):
        w, p = self.weights, self.params
        value = w[key] * torch.exp(-error / p[key]["std"]**2)
        if "command_threshold" in p[key]:
            value = value * (cmd.abs().amax(1) < p[key]["command_threshold"])
        return value

    def pd_torque(self, previous, action):
        """动作下发瞬间的名义 PD 力矩。Q 是相对默认站姿的关节角。"""
        ctrl = self.ctrl
        error = ctrl["action_scale"] * action - previous[:, Q]
        torque = ctrl["kp"] * error - ctrl["kd"] * previous[:, DQ] / ctrl["dq_scale"]
        return torque.clamp(-ctrl["torque_limit"], ctrl["torque_limit"])

    def mechanical_power(self, previous, torque):
        """策略步起点功率近似（W）。先逐关节取绝对值，正负功不能抵消。"""
        dq = previous[:, DQ] / self.ctrl["dq_scale"]
        return (torque * dq).abs().sum(1)

    def energy_terms(self, previous, cmd, torque):
        """预算只依赖未缩放的指令。idle_w 保证静止时分母严格为正。"""
        cfg = self.energy
        speed = torch.linalg.vector_norm(torch.stack(
            (cmd[:, 0], cmd[:, 1], cfg["yaw_radius_m"] * cmd[:, 2]), dim=1), dim=1)
        budget = cfg["idle_w"] + cfg["joules_per_m"] * speed
        power = self.mechanical_power(previous, torque)
        return cfg["weight"] * torch.exp(-power / budget), power, budget

    def motion_terms(self, previous, state, terrain, older_action):
        """未乘 dt 的加权分项。older_action 为 a[t-2]，缺少历史时跳过这一项。"""
        w, p, cfg = self.weights, self.params, self.motion
        standing = ((state[:, COMMAND] / self.cmd_scale).square().sum(1) < 1.e-6).float()
        delta = state[:, LAST] - previous[:, LAST]
        terms = {"stand_action_rate": -cfg["stand_action_rate"] * standing * delta.square().sum(1)}
        if older_action is not None:
            second = delta - (previous[:, LAST] - older_action)
            terms["action_smoothness"] = w["action_smoothness_l2"] * second.square().sum(1)

        # 预测器每个控制周期给一次速度。先恢复 rad/s，再计算 20 ms 内平均加速度。
        acc = (state[:, DQ] - previous[:, DQ]) / (self.ctrl["dq_scale"] * self.dt)
        cap = p["dof_acc_l2"]["penalty_cap"]
        acc_cost = acc.clamp(-cap**0.5, cap**0.5).square().sum(1).clamp_max(cap)
        terms["joint_acc"] = w["dof_acc_l2"] * acc_cost

        pos, vel = self.feet(state)
        x, y, _ = pos.unbind(-1)
        lateral = p["feet_lateral_distance"]
        low, high = lateral["minimum_distance"], lateral["maximum_distance"]
        width = y[:, ::2] - y[:, 1::2]
        excess = (torch.relu(low - width) + torch.relu(width - high)) / low
        length = p["feet_longitudinal_distance"]["minimum_distance"]
        deficit = torch.relu(1. - (x[:, :2] - x[:, 2:]) / length)
        terms["feet_lateral"] = cfg["spacing_scale"] * w["feet_lateral_distance"] * excess.square().sum(1)
        terms["feet_longitudinal"] = cfg["spacing_scale"] * w["feet_longitudinal_distance"] * deficit.square().sum(1)

        height = foot_height(pos, terrain)
        speed = torch.linalg.vector_norm(vel[:, :, :2], dim=-1)
        target = p["feet_clearance"]["target_height"]
        terms["feet_clearance"] = w["feet_clearance"] * ((height - target).square() * speed).sum(1)
        clearance_weight = cfg.get("swing_clearance", 0.0)
        if clearance_weight:
            deficit = (1. - height / target).clamp_min(0.)
            terms["swing_clearance"] = -clearance_weight * (deficit.square() * speed).sum(1)
        # 鞋底距 toe_link 原点约 39 mm。近地权重只估计滑动风险，不假设读到了接触力。
        near_ground = torch.sigmoid((.05 - height) / .01)
        terms["near_ground_slip"] = -cfg["near_ground_slip"] * (near_ground * speed.square()).mean(1)
        ground_weight = cfg.get("stand_ground", 0.0)
        if ground_weight:
            # 与最低足相差超过 1 cm 才计费，抵消地形和机身高度的共同预测偏差。
            lift = (height - height.amin(1, keepdim=True) - .01).clamp_min(0.) / .01
            terms["stand_ground"] = -ground_weight * standing * lift.square().sum(1)
        terms["stand_foot_speed"] = -cfg["stand_foot_speed"] * standing * vel.square().sum(2).mean(1)
        # 先取四足平均再平方，交替抬落可以相互抵消，不指定哪两条腿配对。
        terms["vertical_sync"] = -cfg["vertical_sync"] * vel[:, :, 2].mean(1).square()
        return terms

    def forward(self, previous, state, terrain, *, older_action=None, contributions=None):
        w, p, ctrl = self.weights, self.params, self.ctrl
        cmd = state[:, COMMAND] / self.cmd_scale
        velocity = state[:, VELOCITY] / VEL_SCALE
        gyro = state[:, GYRO] / ctrl["gyro_scale"]
        xy = (cmd[:, :2] - velocity[:, :2]).square().sum(1)
        yaw = (cmd[:, 2] - gyro[:, 2]).square()
        height = terrain[:, 7] / 5.0 + 0.5
        if not self.dt_scale:
            reward = (self.bonus + self._tracking(cmd, "track_lin_vel_xy_exp", xy)
                      + self._tracking(cmd, "track_ang_vel_z_exp", yaw)
                      + self._tracking(cmd, "track_lin_vel_xy_stand_exp", xy)
                      + self._tracking(cmd, "track_ang_vel_z_stand_exp", yaw))
            reward = reward + w["lin_vel_z_l2"] * velocity[:, 2].square()
            reward = reward + w["ang_vel_xy_l2"] * gyro[:, :2].square().sum(1)
            reward = reward + w["flat_orientation_l2"] * state[:, GRAVITY][:, :2].square().sum(1)
            hp = p["base_height_l2"]
            reward = reward + w["base_height_l2"] * (
                (height - hp["target_height"]) / hp["height_scale"]).square()
            reward = reward - self.posture * (state[:, Q] / 0.35).square().mean(1)
            reward = reward - self.action_penalty * state[:, LAST].square().mean(1)
            delta = state[:, LAST] - previous[:, LAST]
            reward = reward + w["action_rate_l2"] * delta.square().sum(1)
            torque = self.pd_torque(previous, state[:, LAST])
            reward = reward + w["dof_torques_l2"] * torque.square().sum(1)
        else:
            reward = (self._tracking(cmd, "track_lin_vel_xy_exp", xy)
                      + self._tracking(cmd, "track_ang_vel_z_exp", yaw))
            if self.energy is None:
                reward = (reward + self._tracking(cmd, "track_lin_vel_xy_stand_exp", xy)
                          + self._tracking(cmd, "track_ang_vel_z_stand_exp", yaw))
            reward = reward + w["lin_vel_z_l2"] * velocity[:, 2].square()
            reward = reward + w["ang_vel_xy_l2"] * gyro[:, :2].square().sum(1)
            reward = reward + w["flat_orientation_l2"] * state[:, GRAVITY][:, :2].square().sum(1)
            hp = p["base_height_l2"]
            reward = reward + w["base_height_l2"] * (
                (height - hp["target_height"]) / hp["height_scale"]).square()
            posture = state[:, Q].square().sum(1)
            standing = (cmd.square().sum(1) < 1e-6).float()
            reward = reward - (self.posture + self.standing_posture * standing) * posture
            reward = reward - self.action_penalty * state[:, LAST].square().mean(1)
            delta = state[:, LAST] - previous[:, LAST]
            reward = reward + w["action_rate_l2"] * delta.square().sum(1)
            torque = self.pd_torque(previous, state[:, LAST])
            torque_weight = w["dof_torques_l2"]
            if self.energy is not None:
                torque_weight = -self.energy["torque_penalty"]
                bonus, power, budget = self.energy_terms(previous, cmd, torque)
                reward = reward + bonus
                if contributions is not None:
                    contributions.update(bonus=bonus.detach() * self.dt,
                                         power_w=power.detach(), budget_w=budget.detach())
            reward = reward + torque_weight * torque.square().sum(1)
            limits = (torch.relu(state[:, Q] - self.soft_high)
                      + torch.relu(self.soft_low - state[:, Q])).sum(1)
            reward = reward + w["joint_pos_limits"] * limits
        if self.motion is not None:
            terms = self.motion_terms(previous, state, terrain, older_action)
            reward = reward + sum(terms.values())
            if contributions is not None:
                factor = self.dt if self.dt_scale else 1.
                contributions.update({k: v.detach() * factor for k, v in terms.items()})
        if self.dt_scale:
            reward = reward * self.dt
        # 平地软门限对齐 PhysX 的硬倾角门限；低高度仍是接触失败的近似。
        upright = -state[:, GRAVITY][:, 2]
        alive = torch.sigmoid(25 * (height - 0.18)) * torch.sigmoid(
            (upright - self.min_upright) * self.inv_tilt_width
        )
        return reward, alive
