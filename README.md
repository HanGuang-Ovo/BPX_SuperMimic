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

## Actor 的可微运动约束

新实验默认开启。旧断点普通续训保留原奖励。要从已有平地策略接入新约束，可以在当前训练结束后开启一个独立实验。下面用第 3400 轮示范，输出自动放入新目录。

```bash
bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 \
  --resume outputs/flat_phase1/model_3400.pt --motion-penalties --iterations 500 \
  --validation-data datasets/bpx_v1.pt
```

显式传入 `--motion-penalties` 会加载当前 [MotionPenaltyCfg](src/bpx_supermimic/tasks/agents/supermimic_cfg.py) 的额外权重。使用 `--no-motion-penalties` 可以关闭整组新增项做对照。续训的共享权重仍由断点中的 rewards 决定，正常续训无需重复传开关。

TensorBoard 的 `motion/*` 是各项对想象短期回报的贡献，包含权重、阶段 1 的 0.02 秒步长、折扣和存活率。负数表示扣分。固定验证窗口首步缺少更早的动作，真值和预测均跳过该步的二阶差分。近地滑动依据足端与局部地形的距离估计，没有接入接触力传感器。详细示例见 [教程第 6 节](docs/tutorial.html#reward)。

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
