"""固定动作开环验证。只读取一次真实起点，按有效转移数汇总各组误差。"""
import hashlib
import math

import torch
from torch.nn import functional as F

from ..contract import VEL_SCALE
from ..storage.validation_dataset import load_windows
from ..tasks.obs_contract import DQ, GRAVITY, GYRO, LAST, Q, SCAN, VELOCITY
from .wm_learner import step_error


def rollout_errors(model, reward, states, actions):
    state = states[:, 0]
    pose = state.new_zeros(len(state), 4)
    terrain = model.terrain(state, pose)
    ctrl = reward.ctrl
    errors = []
    for i, action in enumerate(actions.unbind(1)):
        previous = state
        state, pose, terrain = model(state, action, pose, terrain)
        truth = states[:, i + 1]
        height = truth[:, SCAN][:, 93:94]
        # 本步动作对应步初指令。新的指令在下一步才生效。
        command = states[:, i, :3]
        reference = torch.cat((command, truth[:, 3:48]), 1)
        state = torch.cat((command, state[:, 3:]), 1)
        # 固定窗口没有起点前第二个动作，双方均跳过首步二阶差分。
        older = states[:, i - 1, LAST] if i else None
        local = model.terrain(truth, torch.zeros_like(pose)) if reward.motion is not None else height.expand(-1, 15)
        predicted, _ = reward(previous, state, terrain, older_action=older)
        actual, _ = reward(states[:, i], reference, local, older_action=older)
        delta = state[:, :48] - truth[:, :48]
        velocity = delta[:, VELOCITY] / VEL_SCALE
        angle = F.cosine_similarity(state[:, GRAVITY], truth[:, GRAVITY]).clamp(-1., 1.).acos()
        errors.append(torch.stack((
            step_error(model, state, terrain, truth, height),
            velocity[:, :2].square().sum(1),
            (delta[:, 5] / ctrl["gyro_scale"]).square(),
            delta[:, Q].square().mean(1),
            (delta[:, DQ] / ctrl["dq_scale"]).square().mean(1),
            (delta[:, GYRO] / ctrl["gyro_scale"]).square().mean(1),
            angle.rad2deg(), (terrain[:, 7] - height[:, 0]).abs() / 5.,
            (predicted - actual).abs(),
        ), dim=1))
    return torch.stack(errors, 1)


class WorldModelValidator:
    def __init__(self, path, cfg, batch_size=512):
        if batch_size < 1:
            raise ValueError("验证批量必须为正")
        self.bank = load_windows(path, cfg)
        self.batch_size = batch_size
        with open(path, "rb") as stream:
            self.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    @torch.no_grad()
    def evaluate(self, model, reward):
        data = self.bank
        device = model.scale.device
        was_training = model.training
        model.eval()
        try:
            rows = [rollout_errors(model, reward, s.to(device), a.to(device)).cpu()
                    for s, a in zip(data["states"].split(self.batch_size),
                                    data["actions"].split(self.batch_size))]
        finally:
            model.train(was_training)
        valid = data["valid"]
        errors = torch.cat(rows).masked_fill(~valid[:, :, None], 0.)
        if not errors.isfinite().all():
            raise FloatingPointError("世界模型在有效验证帧上产生非有限误差")
        means = errors.sum((0, 1)) / valid.sum()
        metrics = {"validation/loss": means[0], "validation/transitions": valid.sum(),
                   "validation/gravity_deg": means[6], "validation/height_mae_m": means[7],
                   "validation/reward_mae": means[8]}
        names = ("xy", "yaw", "joint_rad", "dq", "gyro")
        for i, name in enumerate(names, 1):
            metrics[f"validation/{name}_rmse"] = means[i].sqrt()
        if "phase" in data:
            from ..tasks.mdp.dynamic_commands import PHASE_NAMES, RECOVERY
            stages = {name: data["phase"] == index for index, name in enumerate(PHASE_NAMES)}
            # 零指令后机身可能仍有明显前冲，和已经站稳的帧分开诊断。
            speed = data["states"][:, :-1, VELOCITY][:, :, :2].norm(dim=-1) / VEL_SCALE
            stages["recovery_moving"] = (data["phase"] == RECOVERY) & (speed > .2)
            for name, selected in stages.items():
                selected = valid & selected
                if selected.any():
                    prefix = f"validation_phase/{name}"
                    mean = errors[selected].mean(0)
                    metrics[f"{prefix}/count"] = selected.sum()
                    metrics[f"{prefix}/xy_rmse"] = mean[1].sqrt()
                    metrics[f"{prefix}/gravity_deg"] = mean[6]
                    metrics[f"{prefix}/loss"] = mean[0]
        length = valid.shape[1]
        for step in sorted({1, 2, 4, 6, 8, 12, 16, length}):
            if step > length:
                continue
            count = valid[:, step - 1].sum()
            metrics[f"validation_count/step_{step}"] = count
            if count:
                mean = errors[:, step - 1].sum(0) / count
                metrics[f"validation_loss/step_{step}"] = mean[0]
                metrics[f"validation_velocity/rmse_{step}step"] = mean[1].sqrt()
        groups = {f"{key}/{name}": data[key] == i for key in ("source", "terrain")
                  for i, name in enumerate(data[key + "_names"])}
        groups.update({"force/pulse": data["pulse"], "force/no_pulse": ~data["pulse"]})
        for name, selected in groups.items():
            mask = valid[selected]
            if not mask.any():
                continue
            group = errors[selected]
            metrics[f"validation_{name}/count"] = mask.sum()
            metrics[f"validation_{name}/loss"] = group[:, :, 0].sum() / mask.sum()
            metrics[f"validation_{name}/joint_rmse_rad"] = (group[:, :, 3].sum() / mask.sum()).sqrt()
            if mask[:, -1].any():
                metrics[f"validation_{name}/last_error"] = group[:, -1, 0].sum() / mask[:, -1].sum()
        result = {k: float(v) for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in result.values()):
            raise FloatingPointError("验证集指标非有限")
        return result
