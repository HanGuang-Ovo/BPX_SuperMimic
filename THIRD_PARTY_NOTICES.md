# 来源与使用范围

- BPX 的 USD、MJCF、URDF、网格及许可来自本机 BPX_HIMLoco，与 BPX_DreamWaQ 的主模型文件一致。机器人资产版权归杭州 MirrorMe Technology 所有，保留 [BSD 3-Clause 原文](assets/LICENSE)。
- 从本机 BPX_HIMLoco 沿用并调整 tasks 下的地形、奖励、控制和课程，runtime/、sim2sim/、MuJoCo 测试、启动与 ONNX 导出流程。部分实现最早来自 BPX_DreamWaQ。教程中七张初始场景图来自本机 BPX_HIMLoco/docs，展示同一 MJCF。未使用其训练模型或数据。原工程的 [来源说明](docs/BPX_HIMLoco_NOTICES.md) 一并保留。
- 参考 [SuperMimic 论文](https://arxiv.org/abs/2610.28480)、[官方实现](https://github.com/HybridRobotics/supermimic) 与 [Go2 速度跟踪扩展](https://github.com/Huangw-NKU/supermimic-go2) 的方法。此处是独立的 BPX 速度跟踪实现，网络、观测、训练任务和仿真后端有差异。未引入上游训练库及权重。
- 本地 .training-deps 是原工作区的 Warp 1.8.1 兼容安装，保留安装包内许可证，未纳入源码版本控制。Isaac Sim、Isaac Lab、PyTorch、Warp、MuJoCo、TensorBoard、ONNX 和 ONNX Runtime 分别按原许可使用。
