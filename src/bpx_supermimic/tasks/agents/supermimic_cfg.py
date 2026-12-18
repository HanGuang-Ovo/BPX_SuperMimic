"""网络与优化参数。采集长度、环境数和控制器见 tasks/rough_env_cfg.py。"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AdaptiveEnergyCfg:
    """按指令分配机械功率预算。只影响可微目标，不改变环境评分。"""

    weight: float = 0.30
    idle_w: float = 10.0             # 静止预算，避免零速除零
    joules_per_m: float = 90.0       # 每增加 1 m/s，额外允许 90 W
    yaw_radius_m: float = 0.30       # 转向角速度换算成等效线速度
    torque_penalty: float = 2.e-5   # 保留弱力矩正则，避免静态大力矩


@dataclass(frozen=True)
class MotionPenaltyCfg:
    """Actor 额外代价，正数表示扣分强度。其余共享项取自 RewardsCfg。"""

    stand_action_rate: float = 0.10   # 零指令时的额外一阶差分平方和
    stand_foot_speed: float = 0.25    # 零指令时四足三维速度平方的均值
    stand_ground: float = 0.10        # 零指令时四足相对最低足过高的平方惩罚
    swing_clearance: float = 0.15     # 摆动足未抬到目标高度的归一化惩罚
    spacing_scale: float = 0.08       # 只缩放想象奖励中的横纵足距代价
    vertical_sync: float = 0.75       # 四足平均竖直速度的平方
    near_ground_slip: float = 0.20    # 近地足端水平滑动



@dataclass(frozen=True)
class SuperMimicCfg:
    history_length: int = 10
    actor_hidden: tuple[int, ...] = (512, 256, 128)
    critic_hidden: tuple[int, ...] = (256, 128)
    model_hidden: tuple[int, ...] = (512, 512, 512)
    buffer_steps: int = 256          # 每台机器人独立保留的策略步数
    warmup_steps: int = 64           # 每次新建经验池都要先用物理仿真填充
    wm_only_iters: int = 125        # 前 125 × 16 次模型更新不训练策略
    model_horizon: int = 8           # 多步监督窗口
    horizon: int = 16                # BPTT 展开长度
    model_batch: int = 1024
    policy_batch: int = 2048
    model_updates: int = 16
    policy_updates: int = 1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    real_critic_weight: float = 0.0  # 物理回放校准实验，默认关闭
    real_critic_window: int = 32
    real_critic_batch: int = 512
    model_lr: float = 2e-4
    actor_lr: float = 2e-4
    critic_lr: float = 2e-4
    lr_decay_iters: int = 10000      # 余弦退火总轮数，0 关闭
    lr_final_frac: float = 0.03
    actor_ramp_iters: int = 500      # 策略开始更新后的 actor 学习率升温轮数
    gamma: float = 0.99
    td_lambda: float = 0.95
    target_tau: float = 0.02
    grad_clip: float = 1.0
    exploration_std: float = 0.12   # 仅物理采样时加到动作上
    action_bound: float = 1.0       # 限制策略输出，防止早期利用模型外推
    bound_features: bool = False    # 在动作解码前约束特征幅度
    action_memory: float = 0.0      # 上次动作在输出中的占比，已包含在导出的 ONNX 内
    action_penalty: float = 0.0     # 惩罚动作均方，降低饱和倾向
    kinematic_prior: bool = False   # 旧断点使用的运动学积分；归一化模型直接预测增量
    posture_penalty: float = 0.02   # 相对站姿的关节偏差平方和
    standing_posture_penalty: float = 0.5  # 全零指令时追加的站姿权重
    survival_bonus: float = 0.0
    trust_penalty: float = 0.0      # 抑制偏离实际采集动作过远的首步
    obs_normalize: bool = True      # 策略输入使用运行统计量归一化
    critic_normalize: bool = True   # Critic 输入使用运行统计量归一化
    wm_normalize: bool = True       # 世界模型输入/输出使用运行统计量
    use_target_critic: bool = False # 新实验直接用在线 Critic 产生目标
    imagine_obs_noise: bool = True  # 想象帧加入与物理环境一致的观测噪声
    adaptive_energy: AdaptiveEnergyCfg | None = field(default_factory=AdaptiveEnergyCfg)
    motion_penalties: MotionPenaltyCfg | None = field(default_factory=MotionPenaltyCfg)
