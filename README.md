# BPX SuperMimic

面向 BPX 四足机器人的多地形盲走速度跟踪实验。Isaac Lab / PhysX 在线采样，原生 PyTorch 拟合动力学，用短时可微轨迹和 Actor-Critic 优化策略。Actor 由 ONNX Runtime 在 MuJoCo 中执行。无外部动作集、无 PPO 教师、无 RSL-RL 训练依赖。

**当前状态**　已经跑通 RTX 4060 上的 1024 环境短测、CPU 训练、断点续训、回放、导出和仿真评测。尚无通过多地形行走验收的权重，不能用于实机。详见 [实测记录](docs/VALIDATION.md)。

- 打开 [离线交互教程](docs/tutorial.html)，从第一条速度指令开始学习。可直接双击 HTML。
- [修改日志](CHANGELOG.md) · [训练参数](src/bpx_supermimic/tasks/agents/supermimic_cfg.py) · [环境配置](src/bpx_supermimic/tasks/rough_env_cfg.py) · [来源与许可](THIRD_PARTY_NOTICES.md)

## 本机快速试验

项目使用已有 isaaclab 与 bpx-sim2sim。无需修改原环境。训练启动器在子进程加载 Isaac Sim 预置的 PyTorch、NumPy 和项目 .training-deps 下的 Warp 1.8.1。复制工作区到其他机器时须另行准备该依赖目录，或指定 BPX_WARP_DIR 指向包含 warp/ 的父目录。

```bash
cd ~/BPX_SuperMimic
python3 scripts/check_project.py
bash scripts/training_python.sh scripts/check_training_env.py
bash scripts/training_python.sh scripts/train.py --headless --device cpu --num-envs 10 --check

# --out 须为新目录。先用两轮测试软件流程。
OMP_NUM_THREADS=4 bash scripts/training_python.sh scripts/train.py --headless --device cpu --num-envs 20 --iterations 2 --wm-only-iters 1 --out outputs/demo
bash scripts/training_python.sh scripts/play.py --headless --device cpu --checkpoint outputs/demo/model_2.pt --play-steps 100
bash scripts/training_python.sh scripts/export_policy.py outputs/demo/model_2.pt

conda activate bpx-sim2sim
python scripts/sim2sim.py outputs/demo/model_2.onnx --verify --direct-policy --command 0.5 0 0 --seconds 8 --no-realtime
python scripts/evaluate_policy.py outputs/demo/model_2.onnx --out outputs/demo/report.json
```

站姿直启用于评分。带窗口的起身、手柄和混合场地测试需正常的图形桌面。无手柄时会自动起身，手柄模式按 RB。

```bash
python scripts/sim2sim.py --config configs/sim2sim/bpx_mixed.toml --policy outputs/demo/model_2.onnx --viewer --velocity-plot
python scripts/sim2sim.py --list-gamepads
```

## 在 MuJoCo 中预览世界模型预测

默认平地配置在策略接管后显示半透明青色机器人。窗口中实心机器人来自 MuJoCo，虚影来自配套世界模型。用 `--no-prediction` 隐藏。配置中的 `prediction_steps = 8` 对应 0.16 s，`prediction_alpha = 0.14` 越小越透明。

给其他断点导出时，以下命令会生成策略、测试向量和配套的 `.world.onnx`。已有策略与本次导出逐字节一致时，只补齐预测文件。文件不一致时用 `--out` 指定新策略路径。

```bash
bash scripts/training_python.sh scripts/export_policy.py outputs/lesson/model_12.pt --world-model
conda activate bpx-sim2sim
python scripts/sim2sim.py outputs/lesson/model_12.onnx --prediction --prediction-steps 8
python scripts/sim2sim.py outputs/lesson/model_12.onnx --no-viewer --direct-policy --no-realtime --log outputs/lesson/actual.csv --prediction-log outputs/lesson/forecast.csv
```

预测 CSV 每个策略周期记录一次。用 `target_time` 对齐实际日志中的 `time`，位置和四元数采用世界坐标，线速度和角速度采用机身坐标，关节顺序与策略一致。推演期间保持当前指令，未预知未来外力、指令变化或 PD 覆盖。地形和机身速度仅供预测使用，盲走策略的输入不变。

## 训练、续训与导出

新建纯平地实验默认对齐倾角：PhysX 真终止、想象的软生存近似和 MuJoCo 直启共用 task.tilt_limit（默认 0.5 rad）。混合地形和缺少开关的旧断点保持原规则。日志 lab/tilt_exceed_rate 是物理末帧超过门限的转移比例，不是整回合失败率。

新实验同时启用阶段 1 平地对齐：关闭外力脉冲、随机推速、执行器延迟和增益/关节摩擦随机化；可微奖励乘策略步长、去掉固定生存奖励并加入关节限位项；策略历史、世界模型输入/输出与 Critic 输入使用运行统计量归一化；世界模型使用归一化 MSE 与误差下限；想象 16 步、策略批量 2048、Critic 5×4、2e-4 余弦退火与 Actor 升温，并给想象帧加入与物理环境一致的观测噪声。旧断点缺少新字段时沿用原公式和旧网络结构；部署仍为 450→12 接口。

旧断点可用 --flat-failure-alignment 显式开启，用 --no-flat-failure-alignment 作对照。两个实验使用不同的新输出目录。先比较零指令站立与固定前进，不把机制修复当作已经学会行走。详见 [源码对照](docs/GO2_COMPARISON.md)。

```bash
# 仅在 CUDA 检查通过后启动
bash scripts/training_python.sh scripts/check_training_env.py --require-cuda
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 --terrain flat --num-envs 256 --iterations 1000 --out outputs/flat_run
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 --resume outputs/flat_run/model_1000.pt --terrain mixed --iterations 2000 --out outputs/mixed_run
bash scripts/training_python.sh -m tensorboard.main --logdir outputs --host 127.0.0.1
```

默认训练 mixed。--iterations 为本次新增轮数。续训加载断点中的配置、网络、优化器和指令课程。并行数或地形构成改变时地形等级重新开始。仿真状态、随机重置和经验池重新建立，不保证逐步复现断点之前的物理序列。实验目录保存 config.json、metrics.jsonl、事件文件和 model_N.pt。导出默认在断点旁生成 ONNX 与 NPZ，可用 --out 指定新的 .onnx 文件。

## 自适应能量实验

`experiment/adaptive-energy` 分支的新训练默认采用 [AdaptiveEnergyCfg](src/bpx_supermimic/tasks/agents/supermimic_cfg.py)。先从头训练平地，避免从已有策略继承 10 Hz 同步蹬地。以下命令手动启动，默认每 50 轮保存一次。

```bash
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 \
  --terrain flat --num-envs 1024 --seed 42 --iterations 5500 --adaptive-energy \
  --validation-data datasets/bpx_v1.pt --validation-interval 20 --out outputs/flat_energy_v1
```

Actor 保留平面和偏航跟踪、机身竖直速度、横滚俯仰角速度、姿态、高度、关节限位、默认与静止站姿、动作一阶变化。去掉两项低速额外跟踪奖金；新训练默认同时启用运动约束（足距、足端净空、摆动净空、近地滑动、竖直同步、动作二阶差分、关节加速度、站立动作/站立足速和站立四足贴地），可用 `--no-motion-penalties` 关闭。动作二阶差分和关节加速度权重已加重以压制高频小幅摆动，站立时额外惩罚高于最低足超过 1 cm 的脚。保留弱力矩正则，未设置步频、相位、对角配对或参考动作。物理环境评分与部署接口保持原样。

每个想象步用步初关节速度与当前动作估算限幅后的 PD 力矩。逐关节绝对机械功率之和为 P。用指令计算预算 B = 10 + 90 × √(vx² + vy² + (0.30 × wz)²)，单位 W。新奖励率增加 0.30 × exp(−P/B)，力矩平方和系数改为 −2e−5。整个奖励率只乘一次 0.02 秒。参数是初始试验值。

| 目的 | 相对上述命令的改法 |
|---|---|
| 隔离能量项 | 增加 `--energy-weight 0` 并将输出改为 `outputs/flat_energy_control`，保持相同种子和力矩系数 |
| 测试原力矩强度 | 增加 `--energy-torque-penalty 0.0001` 并使用另一个新目录 |
| 关闭运动约束保留能量 | 增加 `--no-motion-penalties`，再切换到新的输出目录 |
| 只保留运动约束 | 增加 `--no-adaptive-energy`，运动约束默认开启 |
| 旧基础目标 | 同时传入 `--no-adaptive-energy --no-motion-penalties` |
| 续训 | 使用 `--resume` 和新的输出目录，默认沿用断点。显式 `--adaptive-energy` / `--motion-penalties` 可切换对应项，两项可同时启用 |

TensorBoard 的 `energy/return` 是能量项对想象短期回报的贡献。`energy/power_w`、`energy/budget_w` 是按折扣和存活率加权的想象步平均值。`lab/pd_power_w` 用带探索动作和采集状态计算同一估计量。三条瓦特曲线均不代表电池读数。评估应关闭探索，按相近实际速度比较每米绝对机械功、足底接触时序和跟踪误差。零速只看功率和漂移。详见[教程第 6 节](docs/tutorial.html#energy)。

## 可选的旧版运动约束

可与自适应能量同时使用，新训练默认两项均开启。旧断点普通续训保留原断点配置。下面用第 3400 轮示范如何单独开启运动约束，输出自动放入新目录。

```bash
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 \
  --resume outputs/flat_phase1/model_3400.pt --motion-penalties --iterations 500 \
  --validation-data datasets/bpx_v1.pt
```

显式传入 `--motion-penalties` 会加载当前 [MotionPenaltyCfg](src/bpx_supermimic/tasks/agents/supermimic_cfg.py) 的额外权重，并保留断点中的自适应能量设置（若存在）。使用 `--no-motion-penalties` 可以关闭整组运动约束做对照。续训的共享权重仍由断点中的 rewards 决定，正常续训无需重复传开关。

TensorBoard 的 `motion/*` 是各项对想象短期回报的贡献，包含权重、阶段 1 的 0.02 秒步长、折扣和存活率。负数表示扣分。固定验证窗口首步缺少更早的动作，真值和预测均跳过该步的二阶差分。近地滑动依据足端与局部地形的距离估计，没有接入接触力传感器。详细示例见 [教程第 6 节](docs/tutorial.html#reward)。

## 平地变速与刹车恢复

新实验默认启用 [DynamicCommandCfg](src/bpx_supermimic/tasks/rough_env_cfg.py)。平地上先保留 20% 的整回合站立，再把余下回合的一半用于变速直行。其余沿用专项直行和网格采样。非平地继续使用原有采样。旧断点不带开关时保留原行为，显式加 `--dynamic-commands` 启用，加 `--no-dynamic-commands` 关闭。

```bash
# 从曾出现前翻的断点做同配置续训，300 为本次新增的示例轮数，输出目录须未占用
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 --terrain flat \
  --resume outputs/flat_motion_gait_v2/model_3800.pt --dynamic-commands --iterations 300 \
  --validation-data datasets/bpx_braking_v1.pt --validation-interval 20 --out outputs/flat_braking_v1

# 重新采集到新文件，已有本机验证集可直接使用
bash scripts/training_python.sh scripts/collect_validation.py --headless --device cpu --braking \
  --num-envs 90 --windows 14 --length 16 --checkpoints outputs/flat_motion_gait_v2/model_3800.pt \
  outputs/flat_motion_gait_v1/model_3000.pt --out datasets/bpx_braking_repeat.pt
```

变速回合先以 0.5–1.0 m/s 巡航 2–4 秒，20% 直接归零，其余按随机 0.75–2.25 m/s² 限速。指令归零后保持 2.5 秒，再低速起步、加速、减速、倒车并返回巡航。回合内各段参数随机，前后换向都会经过零速附近。运动指令在每个施力步开始前确定，下一条指令只会在该步评分后进入 Actor 历史。动态回合不参与指令网格扩展。

世界模型对训练回放中的制动与恢复转移赋 2 倍相对权重，按有效权重总和归一化。Actor 奖励不变。`command/*_fraction` 表示实际采样阶段占比，`model/brake_recovery_fraction` 表示模型批次中有效制动和恢复帧占比，`model/loss` 仍是未加权均值，`model/weighted_loss` 是反传目标。

[制动验证集](datasets/bpx_braking_v1.pt) 与 [原始基线报告](outputs/validation_bpx_braking_v1.json) 用于独立开环评测。先按相同断点来源和轨迹比较 `validation_phase/brake/xy_rmse`、`validation_phase/recovery_moving/xy_rmse` 与对应的 `gravity_deg`。恢复期中水平实速大于 0.2 m/s 的帧单列为 recovery_moving。原混合验证集仍可单独使用。另在 MuJoCo 中复测 0.5、0.8、1.0 m/s 多个松杆时刻的停车结果。

## Go2 源码对照与世界模型验证

[逐项对照和全部 14 个断点实测](docs/GO2_COMPARISON.md) · [验证集](datasets/bpx_v1.pt) · [原始报告](outputs/validation_bpx_v1.json)

新训练默认先采 64 步，再用前 125 轮单独拟合世界模型，第 126 轮开始更新策略。纯模型阶段没有 policy/return 曲线。上面的两轮示例专门把预热缩短为一轮。旧断点保留旧设置。

```bash
# 本机已采集 bpx_v1.pt。训练时每 20 轮和结束时对固定数据做开环验证。
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 --terrain flat \
  --iterations 500 --validation-data datasets/bpx_v1.pt --validation-interval 20
```

不传 --validation-data 时只记录在线训练指标。续训时需再次传入验证集，实验目录的 validation.json 可核对哈希。验证数据不参与梯度更新。物理回放校准默认关闭，可在独立对照实验中加 --real-critic-weight 0.25，权重仅为试验值。校准从训练池计算，critic/real_bias 为在线 Critic 预测减去物理多步目标。

## 代码结构

| 路径 | 作用 |
|---|---|
| scripts/ | 训练、回放、检查、导出、评测入口 |
| assets/robots/bpx/ | 训练 USD 和部署 MJCF，含 URDF 与网格 |
| src/bpx_supermimic/tasks/ | Gymnasium 注册、环境、课程与基础奖励 |
| src/bpx_supermimic/modules/ | 策略、价值网络和残差动力学 |
| src/bpx_supermimic/algorithms/ | 多步监督、可微地形采样、想象、BPTT、断点 |
| src/bpx_supermimic/storage/ | 历史与分环境经验池 |
| src/bpx_supermimic/runtime/ | 观测、关节、手柄、行为与起身 |
| src/bpx_supermimic/sim2sim/ | MuJoCo 机器人、地形、物理循环与监控 |
| configs/sim2sim/ | 独立仿真参数，训练不读取 |

环境奖励用于诊断，策略梯度来自 [可微奖励](src/bpx_supermimic/algorithms/differentiable_rewards.py)。地形和真值仅用于训练。单帧顺序为指令、角速度、投影重力、相对关节角、关节速度、上一步动作。10 帧最新在前，复位补零。物理 200 Hz，策略 50 Hz。不同项目即使输入同为 450 维，策略也不兼容。
