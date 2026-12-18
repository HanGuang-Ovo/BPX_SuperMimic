"""在独立 Isaac Lab 进程采集固定验证轨迹，不初始化训练器或经验池。"""
import argparse
from pathlib import Path

import warp
from isaaclab.app import AppLauncher

from bpx_supermimic.config import load_config, validate
from bpx_supermimic.tasks import TASK_ID, register


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-envs", type=int, default=80)
    parser.add_argument("--windows", type=int, default=8, help="每个来源每个环境的窗口数")
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--terrain", choices=["mixed", "flat"], default="mixed")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.out.exists() or min(args.length, args.windows, args.num_envs) < 1:
        parser.error("请使用新文件名，环境数、窗口数和长度必须为正")
    cfg = load_config()
    cfg["training"].update(num_envs=args.num_envs, seed=args.seed)
    if args.terrain == "flat":
        cfg["terrain"]["proportions"] = [0.] * 6 + [1.]
    validate(cfg)
    if args.device == "cpu":
        args.kit_args += " --/log/channels/omni.physx.plugin=error"
    launcher = AppLauncher(args)
    try:
        import gymnasium as gym
        import torch
        from bpx_supermimic.tasks.rough_env_cfg import BPXRoughEnvCfg
        from bpx_supermimic.tasks.vec_env import BPXVecEnv

        register()
        torch.manual_seed(args.seed)
        lab = BPXRoughEnvCfg(settings=cfg)
        lab.sim.device = args.device
        env = gym.make(TASK_ID, cfg=lab)
        try:
            collect(BPXVecEnv(env, cfg), cfg, args)
        finally:
            env.close()
    finally:
        launcher.app.close()


def collect(vec, cfg, args):
    import torch
    from bpx_supermimic.algorithms.checkpoint import read_checkpoint
    from bpx_supermimic.contract import ACTIONS
    from bpx_supermimic.modules.actor_critic import Actor
    from bpx_supermimic.storage.validation_dataset import VERSION, record_window, signature

    base = vec.env.unwrapped
    course = base.terrain_progress
    names = ["zero", "smooth"] + [p.stem for p in args.checkpoints]
    if len(set(names)) != len(names):
        raise ValueError("请使用来源名不同的断点")
    rows = []
    for index, name in enumerate(names):
        if index < 2:
            action = torch.zeros(args.num_envs, ACTIONS, device=args.device)

            def policy(history):
                if index == 1:
                    action.mul_(.85).add_(torch.randn_like(action), alpha=.08).clamp_(-.6, .6)
                return action
        else:
            checkpoint = read_checkpoint(args.checkpoints[index - 2])
            old = checkpoint["config"]
            if signature(old) != signature(cfg) or old["agent"]["history_length"] != cfg["agent"]["history_length"]:
                raise ValueError(f"断点 {name} 与采集环境不兼容")
            policy = Actor(old).to(args.device).eval()
            policy.load_state_dict(checkpoint["actor"])
        vec.seed = args.seed + index
        vec.reset()
        for _ in range(args.windows):
            levels = base.scene.terrain.terrain_levels.long().cpu().clone()
            row = record_window(vec, policy, args.length)
            row.update(terrain=course.kinds.long().cpu(), level=levels, source=torch.full_like(levels, index))
            rows.append(row)
        print(f"已采集 {name}，共 {len(rows) * args.num_envs} 个窗口")
    data = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
    data.update(version=VERSION, signature=signature(cfg), config=cfg, source_names=names,
                terrain_names=course.names, checkpoints=[str(p) for p in args.checkpoints])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(data, stream)
    print("保存验证集", args.out, tuple(data["actions"].shape))


if __name__ == "__main__":
    main()
