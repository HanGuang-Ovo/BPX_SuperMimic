# BPX SuperMimic 修改日志

每次修改按日期追加，记录涉及文件、行为变化、验证结果及未验证项。训练超参数和模型则分别保存在各次实验目录。

## 2026-12-18

### 01　建立独立工作区
- 从本机 BPX_HIMLoco 迁入 BPX 资产、Isaac Lab 环境和 MuJoCo 闭环，沿用关节映射、地形课程和手柄起身逻辑。
- 训练启动器在子进程内加载 isaaclab，工程本地提供 Warp 1.8.1，不更改原环境。移除原算法入口，部署模型使用独立格式标记。

### 02　建立观测与动力学接口
- 增加 tasks/vec_env.py、storage/、modules/ 和地形采样器。策略接收 10×45 维历史，训练特权帧另含速度、外力和高度扫描。终止后清零历史，训练保留复位前末帧。
- 训练环境版本、资产路径检查通过。当前会话 CUDA 不可用，暂未验证 GPU 采样。

### 03　接入可微目标和策略优化
- algorithms/ 增加多步 Huber 动力学损失、短时想象、尾端价值、λ 回报与目标网络软更新。动态查询局部地形，策略优化期间固定模型权重。
- 速度、站立、姿态、高度、力矩与动作差分使用训练配置中的权重。离散接触项保留在 Lab 评分中，不参与反传。

### 04　训练入口、续训和仿真验证
- 新增 train.py、play.py、export_policy.py 和 evaluate_policy.py。保存三套优化器、四个网络、地形等级及指令课程，按模型记录的参数推理。
- 在 CPU 实测 10 个环境提前超时，20 个环境训练 12 轮，断点续训至第 14 轮并回放。第 12 轮模型 PyTorch/ONNX 误差小于 5e-8，但 0.5 m/s 指令下四秒位移为 -0.009 m，未学会行走。
- 测试通过 1 项工作区检查、6 项训练测试和 12 项 MuJoCo 测试。训练测试含冻结模型反传、梯度方向通路、经验池跨环及复位屏蔽。

### 05　稳定性对照与地形验收
- 40 环境基线 cpu_mixed 的第 100 轮模型在 0.5 m/s 指令下 0.84 s 触发倾角限制，仅前进约 0.34 m。第 300 轮也提前终止，尚未到达地形入口。七类评测已写入 outputs/cpu_mixed/evaluation_*.json。
- 增加关节角和重力向量的运动学积分、姿态正则与课程统计。监督窗口从 4 调至 6 步，Actor 学习率从 3e-4 调至 1e-4，输出幅度从 1.6 调至 1.0，首步动作偏差约束从 0.05 调至 0.5。保留旧快照参数。这些改动合并测试，不能单独归因。
- CPU 模式在未手动指定日志级别时将 omni.physx.plugin 限制为错误级别，避免每个接触面重复输出材质索引警告。可通过 --kit_args='--/log/channels/omni.physx.plugin=warning' 查看原始警告。GPU 路径保持默认设置。

### 06　记录动作饱和与策略部署行为
- cpu_prior 训练 500 轮，采用新的积分规则，平地第 450 轮跑满 8 秒却后退约 0.33 m。第 500 轮只坚持 0.58 秒。测得 ONNX 与 PyTorch 最大动作差 1.79e-7，排查重点转向学习过程。
- 新增 bound_features、action_memory、action_penalty 和 lab/action_saturation。用 tanh 约束解码输入，输出混合 40% 历史动作与 60% 新动作，并将混合运算内置到 ONNX。断点未包含新字段时沿用原行为。
- 训练测试使用独立的四步小窗口，避免修改正式窗口后超出测试用五步经验池。默认六步监督由真实 Isaac Lab 实验覆盖。

### 07　初学者教程与最终检查
- 新增 README、来源说明、docs/tutorial.html 和 docs/VALIDATION.md。HTML 含 12 章、7 张嵌入式 BPX 场景图、PD / 频率 / 奖励计算器、操作命令及自测题。页面通过 HTML5 解析，使用独立 JS 测试验证导航和三种计算结果，未用桌面浏览器实测剪贴板。
- 最终代码通过工作区、训练和仿真共 19 项测试；平地两轮切换混合地形续训一轮后可回放。cpu_bounded 跑完 300 轮，评测时 ONNX 对照最大差 2.98e-7。第 200 轮平地 8 秒前进 0.109 m，第 300 轮 0.30 秒触发倾角限制。六类障碍场景均未抵达入口，未选定部署权重。
- 当前环境未验证 CUDA、桌面窗口与实体手柄。后续按 AGENTS.md 继续记录修改。

### 08　按 SuperMimic Go2 对照训练、固定轨迹验证与物理价值校准

- 参考 Huangw-NKU/supermimic-go2 的 ee0ddb2，逐项差异与保留项见 docs/GO2_COMPARISON.md。保留 1024 环境、model_batch=1024、model_updates=16。tasks/agents/supermimic_cfg.py 和训练器将新实验预填充调至 64 步，前 125 轮只拟合动力学。监督 8 步，策略每轮 1 × 512，Critic 按固定目标训练 2 遍各 4 批。旧配置缺少新增字段时沿用旧节奏。
- scripts/collect_validation.py、evaluate_world_model.py、storage/validation_dataset.py 和 algorithms/wm_validator.py 新增独立采集、跨断点评测与按来源、地形、预测步数分组的 TensorBoard 记录。scripts/train.py 支持验证集、间隔、预热与物理校准参数。数据集与训练池相互隔离，.gitignore 排除本地验证张量。
- algorithms/wm_learner.py 共用开环误差，新增训练末步统计。policy_learner.py 分别记录想象短期回报和尾部估值。real_value.py、storage/replay_buffer.py 增加可选的训练池物理多步目标，默认关闭。同步 README、教程、验证说明与训练测试。
- 采集 datasets/bpx_v1.pt 的 2 万个窗口，含 312295 个有效转移。14 个旧断点结果写入 outputs/validation_bpx_v1.json，所有地形均为课程第 0 级。工作区、算法和 MuJoCo 共 23 个测试通过。CPU 40 环境和 GPU 1024 环境均完成 3 轮短测，使用 1 轮预热和 0.25 校准权重。旧断点 200→201 续训通过。ONNX 对照最大误差约 2.98e-8，无窗口 MuJoCo 运行 1 秒后位移 −0.073 m。尚未验证长训练收敛、高等级地形、图形窗口及实机。

### 09　零基础教材式扩写
- 在 docs/tutorial.html 增加从速度指令入门的训练闭环图、逐步手算、两种八步的对照、源码阅读路径、四层验证与故障排查；保留原有图片、交互和实验数据。
- 验证新增章节、目录锚点、相对源码链接、嵌入式图片及算例；未重新训练、运行机器人或修改算法、配置及权重。

### 10　对齐纯平地的硬失败与想象软生存

- 借鉴 Go2 的共享直立度门限思路，为纯平地训练增加基于 tilt_limit 的 PhysX 真终止及想象软生存项。新平地默认开启，旧快照和混合地形保持原规则，并可用命令行显式切换。
- 新增 lab/tilt_exceed_rate 诊断及边界、梯度与旧配置回归。未修改权重或既有运行，长训收敛与实机尚未验证。
- 本机验证：工程 1 项、训练 12 项、MuJoCo 12 项通过。CPU PhysX 注入 0、0.4、+0.6、−0.6 rad，旧规则均不触发倾角终止，新规则仅后两项触发；复位前末帧与复位历史分离。开关两组各跑两轮，均从模型拟合切换到策略更新并保存临时断点；不代表策略收敛。

### 11　阶段 1 纯平地最小对齐

- 新增 modules/norm.py 运行统计量归一化。modules/actor_critic.py 为策略历史（obs_normalize）和 Critic 输入（critic_normalize）增加可选归一化；modules/world_model.py 为世界模型输入/输出（wm_normalize）增加归一化、误差下限和零初始化输出层，并改为直接预测增量（关闭运动学先验），新增 update_norm。
- algorithms/wm_learner.py 在新实验使用归一化 MSE 与按物理量换算的误差下限（旧断点仍为固定 scale + Huber），每次模型更新前用采样窗口起点更新输入/输出统计。algorithms/differentiable_rewards.py 按 rewards.dt_scale 切换：新实验奖励乘 CONTROL_DT、去掉固定 survival_bonus、加入软关节限位和站立姿态项、对齐 Go2 跟踪/正则权重，并构造与物理环境一致的想象观测噪声；旧快照沿用原公式。algorithms/imagination.py 在想象帧加入该噪声；algorithms/policy_learner.py 新实验更新 Critic 归一化统计并用在线 Critic 计算 λ 目标与尾部估值，旧快照仍用目标网络；algorithms/supermimic_runner.py 在采集时更新策略归一化统计，并加入余弦退火和 Actor 学习率升温（旧配置无字段时保持常数学习率）。
- tasks/agents/supermimic_cfg.py 新默认：horizon 16、policy_batch 2048、critic_epochs 5、lr 2e-4、lr_decay_iters 10000、actor_ramp_iters 500、action_memory 0、bound_features 关、action_penalty/trust_penalty/survival_bonus 0、kinematic_prior 关、posture_penalty 0.02 + standing_posture_penalty 0.5、obs/critic/wm_normalize 开、use_target_critic 关、imagine_obs_noise 开。tasks/rough_env_cfg.py 新默认关闭外力脉冲和推速/延迟/增益/关节摩擦随机化，新增 q_noise 并在 configure_observations 使用，push 速度为 0 时移除事件；奖励权重按 Go2 对齐并加入 rewards.dt_scale。runtime/joints.py 增加 URDF 相对关节限位常量；config.py 校验新增字段。
- 兼容性：旧断点缺少新字段时模块结构与奖励公式保持原行为；部署输入仍为 450 维历史、输出 12 维动作，ONNX 内部包含新增归一化 buffer。已修改 tests/training/test_supermimic.py 并新增归一化、奖励缩放/限位、旧配置兼容和学习率调度回归。
- 验证结果：训练 16 项、工程 1 项、MuJoCo 12 项测试通过；check_project、训练环境检查和 Isaac Lab CPU `--check` 通过。`outputs/phase1_smoke_20261218` 完成 20 环境 2 轮 CPU 训练，模型损失 2.96→2.02、策略回报 0.208；导出 ONNX 对照最大误差 4.84e-8，MuJoCo 1 秒 --verify 运行完成并退出。旧断点 `outputs/20261218-154924/model_100.pt` 能按旧路径加载，新的 smoke 断点按新路径加载。尚未验证：GPU 长训练收敛、实际速度跟踪能力、阶段 2 粗糙地形扩展、图形窗口与实机。
- 范围说明：本次按“前两个阶段 = 阶段 0（保留基线）＋阶段 1（纯平地最小对齐）”实施，阶段 2 待平地验证后再接入。当前运行中的 `outputs/flat_aligned_20261218-162415` 在启动时已加载旧配置，本次修改不会改变其行为，保留作为基线；新实验必须使用新的 `--out` 目录，不能用旧断点 resume 来套用新配置。
- 新平地训练入口（先做短测确认 8 GB 显存是否容纳 policy_batch=2048、horizon=16）：`bash scripts/training_python.sh scripts/train.py --headless --device cuda:0 --terrain flat --num-envs 1024 --iterations 10000 --validation-data datasets/bpx_v1.pt --validation-interval 20 --out outputs/flat_phase1`。

### 12　把动作、关节和足端运动约束接入 Actor

- algorithms/differentiable_rewards.py、imagination.py、policy_learner.py 将二阶动作差分、控制周期平均关节加速度、零速指令动作变化、站立足速、四足平均竖直速度、近地滑动、足端净空及横纵足距纳入短期奖励和 λ 目标。用回放第二帧补足起点历史，后续使用可微预测链。新增 9 条 motion/* 折扣分项。未改变 Isaac Lab 的环境评分。
- algorithms/foot_kinematics.py 按 BPX MJCF 的 X-Y-Y 轴顺序、腿长、质心和关节零位计算 toe_link 位置与速度，在 15 点地形网格上估算足高。近地项是运动学近似。storage/replay_buffer.py、algorithms/real_value.py、wm_validator.py 同步历史和地形信息，固定验证集缺少起点前第二个动作时双方都跳过首步二阶差分。
- tasks/agents/supermimic_cfg.py、config.py、scripts/train.py 增加 MotionPenaltyCfg、检查和 --motion-penalties / --no-motion-penalties。新实验默认开启，旧断点默认维持原目标。README 和 docs/tutorial.html 记录公式、续训开关和指标。已运行进程及其原始断点未改动。
- 对第 3400 轮策略采集的 512 个起点使用相同想象噪声。直接沿用足距权重时横向项约占新增扣分 84%。将 Actor 足距权重系数设为 0.08、竖直同步权重设为 0.75 后，该占比约 28%，开启前后 Actor 梯度差的 L2 范数约 0.320。参数为初始试验值。
- 128 组随机姿态和速度与 MuJoCo 正运动学及雅可比对照，最大绝对位置误差 7.53e-8 m、速度误差 7.71e-7 m/s 以内。新增 tests/training/test_motion_penalties.py，训练 22 项、工程 1 项、MuJoCo 12 项均通过。CPU 40 环境从 3400 续训 2 轮并启用 0.25 物理校准和完整验证集。一次在保存后 Isaac Sim 的 SimulationApp.close 出现段错误，同参复跑正常退出，结果相同。新断点未重复传开关又成功续训 1 轮，9 项记录正常。
- 临时测试断点 ONNX 对照最大绝对误差约 5.07e-7。MuJoCo 平地 0.5 m/s 指令下 8 秒前进 2.84 m，前进和零速膝动作主频仍为 10 Hz 和 20 Hz。短测未证明抖动改善，未验证新版 GPU 长训练、复杂地形表现或实机。
