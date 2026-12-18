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
    parser.add_argument("--braking", action="store_true", help="专项平地巡航、松杆制动和零速恢复验证集")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.out.exists() or min(args.length, args.windows, args.num_envs) < 1:
        parser.error("请使用新文件名，环境数、窗口数和长度必须为正")
    cfg = load_config()
    if args.braking:
        if not args.checkpoints or args.num_envs < 9 or args.windows * args.length < 100:
            parser.error("制动验证需要策略断点、至少 9 个环境和至少 100 个连续记录步")
        args.terrain = "flat"
        cfg["task"]["standing_probability"] = 0.
        cfg["task"]["dynamic_commands"]["probability"] = 1.
    else:
        cfg["task"]["dynamic_commands"] = None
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


def brake_windows(vec, policy, cfg, args):
    """在同一条物理轨迹上切窗口。预跑或刹车中失败的环境不能以新回合冒充恢复。"""
    import torch
    from bpx_supermimic.storage.validation_dataset import record_window
    from bpx_supermimic.tasks.mdp.dynamic_commands import BRAKE, RECOVERY

    term = vec.env.unwrapped.grid_command
    dt = cfg["control"]["dt"] * cfg["control"]["decimation"]
    warm = round(2.5 / dt)
    total = args.windows * args.length
    ids = torch.arange(args.num_envs, device=vec.state.device)
    speeds = vec.state.new_tensor([.5, .8, 1.])[ids % 3]
    rates = vec.state.new_tensor([0., .75, 1.5])[(ids // 3) % 3]
    delay = (ids // 9) % 14
    term.dynamic.brake_trial(term.command, speeds, rates, warm + delay)
    scaled = term.command * vec.state.new_tensor(cfg["control"]["cmd_scale"])
    vec.state[:, :3] = scaled
    vec.history[:, :3] = scaled
    phases = []

    def actor(history):
        phases.append(term.dynamic.phase.clone())
        return policy(history)

    trace = record_window(vec, actor, warm + total)
    phase = torch.stack(phases, dim=1).cpu()
    valid = trace["valid"]
    if not all(((phase == k) & valid).any() for k in (BRAKE, RECOVERY)):
        raise ValueError("策略未采到有效的制动及恢复转移，请换用已学会行走的断点")
    for start in range(warm, warm + total, args.length):
        end = start + args.length
        keep = valid[:, start]
        if not keep.any():
            continue
        row = {key: x[keep, start:end + int(key == "states")] for key, x in trace.items()}
        row.update(phase=phase[keep, start:end], brake_vx=speeds.cpu()[keep],
                   brake_rate=rates.cpu()[keep])
        yield keep, row


def collect(vec, cfg, args):
    import torch
    from bpx_supermimic.algorithms.checkpoint import read_checkpoint
    from bpx_supermimic.contract import ACTIONS
    from bpx_supermimic.modules.actor_critic import Actor
    from bpx_supermimic.storage.validation_dataset import VERSION, record_window, signature

    base = vec.env.unwrapped
    course = base.terrain_progress
    baseline = [] if args.braking else ["zero", "smooth"]
    names = baseline + [p.stem for p in args.checkpoints]
    if len(set(names)) != len(names):
        raise ValueError("请使用来源名不同的断点")
    rows = []
    for index, name in enumerate(names):
        if index < len(baseline):
            action = torch.zeros(args.num_envs, ACTIONS, device=args.device)

            def policy(history):
                if index == 1:
                    action.mul_(.85).add_(torch.randn_like(action), alpha=.08).clamp_(-.6, .6)
                return action
        else:
            checkpoint = read_checkpoint(args.checkpoints[index - len(baseline)])
            old = checkpoint["config"]
            if signature(old) != signature(cfg) or old["agent"]["history_length"] != cfg["agent"]["history_length"]:
                raise ValueError(f"断点 {name} 与采集环境不兼容")
            policy = Actor(old).to(args.device).eval()
            policy.load_state_dict(checkpoint["actor"])
        vec.seed = args.seed + index
        vec.reset()
        if args.braking:
            levels = base.scene.terrain.terrain_levels.long().cpu().clone()
            kinds = course.kinds.long().cpu().clone()
            for keep, row in brake_windows(vec, policy, cfg, args):
                row.update(terrain=kinds[keep], level=levels[keep], source=torch.full_like(levels[keep], index))
                rows.append(row)
            print(f"已采集 {name} 制动与恢复，累计 {sum(len(r['valid']) for r in rows)} 个窗口")
            continue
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
