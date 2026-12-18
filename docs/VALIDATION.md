# 验证与已知边界

2026-12-18，使用本机 Isaac Lab 2.2.1、Isaac Sim 5.0.0、PyTorch 2.7.0 与 MuJoCo 3.13.0。下文早期实验均使用 CPU。另见 [Go2 源码对照与 14 个断点验证](GO2_COMPARISON.md)。

更新后已用 40 个 CPU 环境和 RTX 4060 Laptop 8GB 的 1024 个 GPU 环境各完成 3 轮。测试专用参数为 --wm-only-iters 1 --real-critic-weight 0.25 --validation-data datasets/bpx_v1.pt。GPU 第三轮含验证耗时约 3.49 秒。旧断点第 200 轮在 CPU 上续训至 201。GPU 短测断点在 MuJoCo 无窗口混合地形中运行 1 秒，ONNX 误差最大约 2.98e-8，向前 0.5 m/s 的指令下位移为 −0.073 m。只验证接口，尚未验证默认 125 轮预热后的长训练收敛、图形桌面、实体手柄或实机。

## 可复查的命令

在项目根目录执行，训练测试和 MuJoCo 测试使用各自的 Python。

```bash
python3 scripts/check_project.py
bash scripts/training_python.sh scripts/check_training_env.py
PYTHONPATH=src python3 -m unittest discover -s tests/project
OMP_NUM_THREADS=4 bash scripts/training_python.sh -m unittest discover -s tests/training
PYTHONPATH=src ~/miniconda3/envs/bpx-sim2sim/bin/python -m unittest discover -s tests/sim2sim
bash scripts/training_python.sh scripts/train.py --headless --device cpu --num-envs 10 --check
```

工作区检查 1 项、训练 6 项、MuJoCo 12 项通过。Kit 的 CPU 运行仍会显示 CUDA、Vulkan 和材料索引相关消息，CPU 场景创建与物理计算可运行。检查退出码和 BPX_CHECK_OK，遇到其他错误应检查完整日志。

- 10 环境强制提前超时，检查 450 维策略历史、238 维特权观测、复位和末帧。
- outputs/cpu_smoke 与 cpu_resume 执行首次 12+2 轮联调。最终代码另在 outputs/final_flat 与 final_mixed 执行 2 轮平地加 1 轮混合地形续训，然后回放 20 步。
- 三组学习实验均使用 40 环境、每轮 8 步、种子 42、混合地形。cpu_mixed 为初版，cpu_prior 增加运动学积分并调整超参数，cpu_bounded 增加特征约束、动作混合和幅度惩罚。参数以各目录 config.json 为准。多项参数同时变化，不能据此对单项改动作因果判断。
- outputs/cpu_prior/model_500.onnx 额外做了混合场地起身接管测试，7 秒结束时 x 为 −0.185 m，不能据此声称完成任务。

## 直接策略评测

固定站姿启动，种子 42，难度 0.3，目标速度为 [0.5, 0, 0]，时长上限 8 秒，机身倾斜超过 0.5 rad 即终止。六类单独障碍从前方 1 m 开始。只有到达入口后才能根据地形条件讨论表现。到达入口也不等于通过。RMSE 只对实际运行时段计算。

| 实验目录 | 轮次 | 平地时长 s | 终点 x m | 平面 RMSE m/s | 状态 |
|---|---:|---:|---:|---:|---|
| cpu_mixed | 100 | 0.84 | 0.337 | 0.245 | tilt_limit |
| cpu_mixed | 300 | 0.54 | -0.274 | 1.208 | tilt_limit |
| cpu_prior | 50 | 8.00 | 0.004 | 0.503 | completed |
| cpu_prior | 100 | 1.32 | 0.375 | 0.344 | tilt_limit |
| cpu_prior | 150 | 1.12 | 0.263 | 0.401 | tilt_limit |
| cpu_prior | 200 | 0.64 | 0.239 | 0.512 | tilt_limit |
| cpu_prior | 250 | 0.32 | -0.071 | 0.835 | tilt_limit |
| cpu_prior | 300 | 0.44 | -0.096 | 0.889 | tilt_limit |
| cpu_prior | 350 | 0.50 | -0.269 | 1.203 | tilt_limit |
| cpu_prior | 400 | 0.54 | -0.300 | 1.197 | tilt_limit |
| cpu_prior | 450 | 8.00 | -0.327 | 0.579 | completed |
| cpu_prior | 500 | 0.58 | -0.292 | 1.113 | tilt_limit |
| cpu_bounded | 50 | 8.00 | 0.049 | 0.496 | completed |
| cpu_bounded | 100 | 0.86 | 0.308 | 0.219 | tilt_limit |
| cpu_bounded | 150 | 1.02 | 0.334 | 0.290 | tilt_limit |
| cpu_bounded | 200 | 8.00 | 0.109 | 0.491 | completed |
| cpu_bounded | 250 | 3.48 | 0.313 | 0.468 | tilt_limit |
| cpu_bounded | 300 | 0.30 | 0.048 | 0.429 | tilt_limit |

最后一次七类场景测试见 [原始评测](../outputs/cpu_bounded/evaluation_300.json)。8 组向量对照的最大动作差为 2.98 × 10⁻⁷。第 300 轮模型没有到达障碍区，实测不能支持具备楼梯、坡面或障碍通过能力的结论。模型未放入 policies/。

## 算法局限

- 动力学预测局限于起点的局部高度图，超界采样沿用边缘。外力未来项设为零，未显式估计全部随机参数。想象中的存活概率来自高度和重力方向近似，实际终止取决于物理接触。
- 模型在历史轨迹上拟合，策略可能产生经验池覆盖不足的动作。想象回报不能替代真实物理仿真。若复现实验，优先对同一批固定指令做平地长时回放，并与真实多步预测误差、动作饱和率和回合终止共同判断。
- 训练日志中的均方根误差包含探索和重置。MuJoCo 的评测是确定性站姿起步，不含传感器随机扰动。不应把两者直接相减作为跨引擎误差。

