"""实验快照。仅使用标准库，启动仿真器前即可校验。"""
from dataclasses import asdict
import json
import math

from .tasks import rough_env_cfg as env
from .tasks.agents.supermimic_cfg import AdaptiveEnergyCfg, MotionPenaltyCfg, SuperMimicCfg


def load_config():
    cfg = {
        "training": asdict(env.TrainingCfg()), "agent": asdict(SuperMimicCfg()),
        "control": asdict(env.ControlCfg()), "task": asdict(env.TaskCfg()),
        "terrain": asdict(env.TerrainCfg()), "randomization": asdict(env.RandomizationCfg()),
        "rewards": env.reward_defaults(),
    }
    return json.loads(json.dumps(cfg, allow_nan=False))


def configure_rewards(cfg, *, energy=None, motion=None, weight=None, torque_penalty=None):
    """无参数时保留快照。能量与运动约束可同时开关，能量权重为零用于等条件对照。"""
    agent = cfg["agent"]
    if motion is not None:
        agent["motion_penalties"] = asdict(MotionPenaltyCfg()) if motion else None
    if energy is not None:
        if energy:
            if agent.get("adaptive_energy") is None:
                agent["adaptive_energy"] = asdict(AdaptiveEnergyCfg())
        else:
            agent["adaptive_energy"] = None
    for key, value in (("weight", weight), ("torque_penalty", torque_penalty)):
        if value is not None:
            if agent.get("adaptive_energy") is None:
                raise ValueError("调整能量实验参数需启用 --adaptive-energy")
            agent["adaptive_energy"][key] = value


def configure_dynamic_commands(cfg, enabled):
    """旧断点按需切换，已调整过的动态参数保留原值。"""
    task = cfg["task"]
    if enabled is False:
        task["dynamic_commands"] = None
    elif enabled:
        if task.get("command_grid") is None:
            raise ValueError("动态指令需要启用 command_grid")
        if task.get("dynamic_commands") is None:
            task["dynamic_commands"] = asdict(env.DynamicCommandCfg())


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
    energy = agent.get("adaptive_energy")
    if energy is not None:
        if not cfg["rewards"].get("dt_scale", False):
            raise ValueError("能量实验要求 dt_scale=True")
        if not isinstance(energy, dict) or energy.keys() != asdict(AdaptiveEnergyCfg()).keys():
            raise ValueError("adaptive_energy 需要完整的能量参数")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in energy.values()):
            raise ValueError("能量参数必须有限且非负")
        if min(energy["idle_w"], energy["joules_per_m"], energy["yaw_radius_m"],
               cfg["control"]["dq_scale"], *cfg["control"]["cmd_scale"]) <= 0:
            raise ValueError("功率预算、转向半径、速度及指令缩放必须为正")
    if motion is not None:
        defaults = asdict(MotionPenaltyCfg())
        required = {"stand_action_rate", "stand_foot_speed", "spacing_scale",
                    "vertical_sync", "near_ground_slip"}
        if (not isinstance(motion, dict) or not required <= set(motion)
                or not set(motion) <= set(defaults)):
            raise ValueError("motion_penalties 含未知或缺少基础运动约束参数")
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
    dynamic = task.get("dynamic_commands")
    if dynamic is not None:
        if not isinstance(dynamic, dict) or dynamic.keys() != asdict(env.DynamicCommandCfg()).keys():
            raise ValueError("dynamic_commands 配置不完整")
        for key in ("probability", "abrupt_stop_probability"):
            if not 0 <= dynamic[key] <= 1:
                raise ValueError(f"{key} 须在 [0, 1] 内")
        for key in ("cruise_vx", "reverse_speed", "slew_rate", "cruise_s"):
            low, high = dynamic[key]
            if not 0 < low <= high or not math.isfinite(high):
                raise ValueError(f"{key} 需要递增的正数范围")
        if dynamic["recovery_s"] <= 0 or dynamic["model_weight"] <= 0:
            raise ValueError("恢复时间和世界模型监督权重须为正")
        if task.get("command_grid") is not None and (
                dynamic["cruise_vx"][1] > task["vx"][1] or -dynamic["reverse_speed"][1] < task["vx"][0]):
            raise ValueError("动态指令超出任务的 vx 范围")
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
