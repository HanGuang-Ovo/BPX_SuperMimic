"""实验快照。仅使用标准库，启动仿真器前即可校验。"""
from dataclasses import asdict
import json
import math

from .tasks import rough_env_cfg as env
from .tasks.agents.supermimic_cfg import MotionPenaltyCfg, SuperMimicCfg


def load_config():
    cfg = {
        "training": asdict(env.TrainingCfg()), "agent": asdict(SuperMimicCfg()),
        "control": asdict(env.ControlCfg()), "task": asdict(env.TaskCfg()),
        "terrain": asdict(env.TerrainCfg()), "randomization": asdict(env.RandomizationCfg()),
        "rewards": env.reward_defaults(),
    }
    return json.loads(json.dumps(cfg, allow_nan=False))


def validate(cfg):
    agent, run = cfg["agent"], cfg["training"]
    for block, names in (
        (run, ("num_envs", "iterations", "steps", "save_every")),
        (agent, ("history_length", "model_horizon", "horizon", "warmup_steps", "buffer_steps",
                 "model_batch", "policy_batch", "model_updates", "policy_updates")),
    ):
        for name in names:
            if type(block[name]) is not int or block[name] < 1:
                raise ValueError(f"{name} 必须为正整数")
    if not agent["model_horizon"] <= agent["warmup_steps"] <= agent["buffer_steps"]:
        raise ValueError("需要 model_horizon ≤ warmup_steps ≤ buffer_steps")
    warmup = agent.get("wm_only_iters", 0)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("wm_only_iters 必须是非负整数")
    for key in ("critic_epochs", "critic_minibatches", "real_critic_window", "real_critic_batch"):
        value = agent.get(key, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} 必须为正整数")
    for key in ("lr_decay_iters", "actor_ramp_iters"):
        if key in agent and (type(agent[key]) is not int or agent[key] < 0):
            raise ValueError(f"{key} 必须为非负整数")
    if "lr_final_frac" in agent:
        final = agent["lr_final_frac"]
        if not math.isfinite(final) or not 0 < final <= 1:
            raise ValueError("lr_final_frac 必须在 (0, 1] 内")
    for key in ("obs_normalize", "critic_normalize", "wm_normalize",
                "use_target_critic", "imagine_obs_noise"):
        if key in agent and type(agent[key]) is not bool:
            raise ValueError(f"{key} 必须为布尔值")
    if "standing_posture_penalty" in agent:
        penalty = agent["standing_posture_penalty"]
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError("standing_posture_penalty 必须有限且非负")
    if "dt_scale" in cfg.get("rewards", {}) and type(cfg["rewards"]["dt_scale"]) is not bool:
        raise ValueError("rewards.dt_scale 必须为布尔值")
    motion = agent.get("motion_penalties")
    if motion is not None:
        if not isinstance(motion, dict) or motion.keys() != asdict(MotionPenaltyCfg()).keys():
            raise ValueError("motion_penalties 需要完整的运动约束参数")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in motion.values()):
            raise ValueError("运动约束权重必须有限且非负")
        if agent["history_length"] < 2:
            raise ValueError("二阶动作差分至少需要两帧历史")
        if cfg["control"]["dq_scale"] <= 0:
            raise ValueError("关节速度缩放必须为正")
    weight = agent.get("real_critic_weight", 0.)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("real_critic_weight 必须有限且非负")
    if weight and (agent.get("real_critic_window", 32) > agent["warmup_steps"] or
                   agent.get("real_critic_batch", 512) < agent.get("critic_minibatches", 1)):
        raise ValueError("物理校准窗口不能超过预填充长度，批量不能小于 Critic 分块数")
    if not 0 <= agent.get("action_memory", 0.) < 1:
        raise ValueError("action_memory 必须在 [0, 1) 内")
    if not 0 < agent["action_bound"] <= cfg["control"]["action_clip"]:
        raise ValueError("策略输出范围必须在控制器限幅内")
    for name in ("gamma", "td_lambda", "target_tau"):
        if not 0 < agent[name] <= 1:
            raise ValueError(f"{name} 必须在 (0, 1] 内")
    task = cfg["task"]
    if type(task.get("flat_failure_alignment", False)) is not bool:
        raise ValueError("flat_failure_alignment 必须为布尔值")
    width = task.get("flat_tilt_softness", 0.02)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("flat_tilt_softness 必须为有限正数")
    tilt = task["tilt_limit"]
    if not math.isfinite(tilt) or not 0 < tilt < math.pi / 2:
        raise ValueError("tilt_limit 必须在 (0, π/2) rad 内")
    ratios = cfg["terrain"]["proportions"]
    if len(ratios) != 7 or min(ratios) < 0 or not math.isclose(sum(ratios), 1.0):
        raise ValueError("七类地形比例之和必须为 1")
    json.dumps(cfg, allow_nan=False)
