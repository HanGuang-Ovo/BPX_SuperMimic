"""将 rough_env_cfg.py 中的奖励接入 Isaac Lab，管理跨步状态和注册。"""
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from ...runtime.joints import JOINTS, LEGS
from ..rough_env_cfg import REWARD_TERMS
from . import rewards as reward_terms


def _entity(selector):
    """每项创建独立的实体配置，避免 Isaac Lab 解析 ID 时污染快照。"""
    if selector == "policy_joints":
        return SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)
    if selector in ("ordered_toes", "ordered_contacts"):
        name = "robot" if selector == "ordered_toes" else "contact_forces"
        return SceneEntityCfg(name, body_names=[f"{leg}_toe_link" for leg in LEGS], preserve_order=True)
    if selector in ("toes", "contacts"):
        name = "robot" if selector == "toes" else "contact_forces"
        return SceneEntityCfg(name, body_names=".*toe_link")
    if selector == "torso_contacts":
        return SceneEntityCfg("contact_forces", body_names="torso")
    return SceneEntityCfg(selector)


def undesired_contacts(env, threshold, sensor_cfg):
    """按最近三帧接触历史计算躯干碰撞项。终止和诊断保留完整四个子步。"""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :3, sensor_cfg.body_ids]
    return (torch.norm(forces, dim=-1).amax(dim=1) > threshold).sum(dim=1)


def make_rewards(params):
    overrides = {
        "dof_torques_l2": reward_terms.joint_torques_l2,
        "dof_acc_l2": reward_terms.joint_acc_l2,
        "undesired_contacts": undesired_contacts,
    }
    terms = {}
    for name in REWARD_TERMS:
        weight = params["weights"][name]
        if weight == 0:
            terms[name] = None
            continue
        func = overrides[name] if name in overrides else getattr(reward_terms, name)
        kwargs = {key: _entity(value) if key in ("asset_cfg", "sensor_cfg") else value
                  for key, value in params["params"][name].items()}
        terms[name] = RewardTermCfg(func=func, weight=float(weight), params=kwargs)
    return terms
