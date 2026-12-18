"""用 Isaac Lab 在线采样并训练，无需参考动作。回放共用相同的环境装配。"""
import argparse
from datetime import datetime
from pathlib import Path

import warp  # Kit 启动前选择本工程的兼容包
from isaaclab.app import AppLauncher

from bpx_supermimic.config import configure_dynamic_commands, configure_rewards, load_config, validate
from bpx_supermimic.paths import OUTPUTS_DIR
from bpx_supermimic.tasks import TASK_ID, register


def arguments(play):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[TASK_ID], default=TASK_ID)
    parser.add_argument("--num-envs", "--num_envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--terrain", choices=("flat", "mixed"))
    if play:
        parser.add_argument("--checkpoint", dest="resume", required=True, type=Path)
        parser.add_argument("--play-steps", type=int, default=1000)
    else:
        parser.add_argument("--iterations", "--max_iterations", type=int, help="本次新增轮数")
        parser.add_argument("--save-every", type=int)
        parser.add_argument("--steps", type=int)
        parser.add_argument("--resume", type=Path, help="训练断点 .pt")
        parser.add_argument("--wm-only-iters", type=int, help="仅训练动力学的总轮数，按断点累计")
        parser.add_argument("--real-critic-weight", type=float, help="物理回放价值校准权重，0 关闭")
        parser.add_argument("--adaptive-energy", action=argparse.BooleanOptionalAction,
                            help="自适应能量约束；新训练默认开启，续训默认沿用快照")
        parser.add_argument("--energy-weight", type=float, help="能量奖励权重，0 用于等条件对照")
        parser.add_argument("--energy-torque-penalty", type=float, help="能量实验的力矩平方扣分系数（非负）")
        parser.add_argument("--motion-penalties", action=argparse.BooleanOptionalAction,
                            help="运动约束（含足距、足端净空、站立四足贴地、摆动净空等）；新训练默认开启，可与自适应能量同时使用")
        parser.add_argument("--flat-failure-alignment", action=argparse.BooleanOptionalAction,
                            help="纯平地统一 PhysX 与想象的倾角门限；关闭可复现基线")
        parser.add_argument("--validation-data", type=Path, help="独立采集的 BPX 固定验证集")
        parser.add_argument("--dynamic-commands", action=argparse.BooleanOptionalAction,
                            help="平地加入制动、恢复、加减速和反向，旧断点需显式启用")
        parser.add_argument("--validation-interval", type=int, default=20)
        parser.add_argument("--check", action="store_true", help="自动复位和末帧检查，不训练")
        parser.add_argument("--out", type=Path, help="新建实验目录，默认使用时间戳")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    state = None
    if args.resume:
        from bpx_supermimic.algorithms.checkpoint import read_checkpoint
        from copy import deepcopy
        state = read_checkpoint(args.resume)
        cfg = deepcopy(state["config"])
    else:
        cfg = load_config()
    if play and args.num_envs is None:
        args.num_envs = 16
    for key in cfg["training"]:
        value = getattr(args, key, None)
        if value is not None:
            cfg["training"][key] = value
    if args.terrain:
        cfg["terrain"]["proportions"] = ([0.]*6 + [1.] if args.terrain == "flat"
                                         else load_config()["terrain"]["proportions"])
    if not play:
        for key in ("wm_only_iters", "real_critic_weight"):
            if getattr(args, key) is not None:
                cfg["agent"][key] = getattr(args, key)
        try:
            configure_dynamic_commands(cfg, args.dynamic_commands)
            configure_rewards(cfg, energy=args.adaptive_energy, motion=args.motion_penalties,
                              weight=args.energy_weight, torque_penalty=args.energy_torque_penalty)
        except ValueError as exc:
            parser.error(str(exc))
        if args.flat_failure_alignment is not None:
            cfg["task"]["flat_failure_alignment"] = args.flat_failure_alignment
        if args.validation_interval < 1:
            parser.error("验证间隔必须为正整数")
    validate(cfg)
    if not play and args.out and args.out.exists():
        parser.error("--out 必须是未占用的新目录")
    return args, cfg, state


def check(vec):
    import torch
    from bpx_supermimic.contract import ACTIONS, FRAME
    vec.reset()
    base = vec.env.unwrapped
    base.episode_length_buf[0] = base.max_episode_length - 1
    target, done, _, _ = vec.step(vec.history.new_zeros(len(vec.history), ACTIONS))
    assert done[0] and base.terminal is not None
    assert torch.isfinite(target).all() and not vec.history[0, FRAME:].any()
    ids, final = base.terminal
    torch.testing.assert_close(target[ids], final)
    print("BPX_CHECK_OK", tuple(vec.history.shape), tuple(target.shape))


def main(play=False):
    args, cfg, state = arguments(play)
    if args.device == "cpu" and "/log/channels/omni.physx.plugin" not in args.kit_args:
        # 本机 CPU 后端逐接触面重复报告材质索引警告，保留错误级别输出。
        print("CPU 模式下 omni.physx.plugin 仅记录错误，可用 --kit_args 恢复警告")
        args.kit_args += " --/log/channels/omni.physx.plugin=error"
    launcher = AppLauncher(args)
    try:
        import gymnasium as gym
        import torch
        from bpx_supermimic.algorithms.checkpoint import restore_course
        from bpx_supermimic.algorithms.supermimic_runner import SuperMimicRunner
        from bpx_supermimic.tasks.rough_env_cfg import BPXRoughEnvCfg
        from bpx_supermimic.tasks.vec_env import BPXVecEnv

        register()
        torch.manual_seed(cfg["training"]["seed"])
        lab = BPXRoughEnvCfg(settings=cfg)
        lab.sim.device = args.device
        env = gym.make(args.task, cfg=lab)
        try:
            vec = BPXVecEnv(env, cfg)
            if state is not None:
                restore_course(env.unwrapped, state)
            if play:
                from bpx_supermimic.modules.actor_critic import Actor
                actor = Actor(cfg).to(args.device).eval()
                actor.load_state_dict(state["actor"])
                vec.reset()
                with torch.no_grad():
                    for _ in range(args.play_steps):
                        if not launcher.app.is_running():
                            break
                        vec.step(actor(vec.history))
            elif args.check:
                check(vec)
            else:
                out = args.out or OUTPUTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
                print("实验目录", out)
                validator = None
                if args.validation_data:
                    from bpx_supermimic.algorithms.wm_validator import WorldModelValidator
                    validator = WorldModelValidator(args.validation_data, cfg)
                runner = SuperMimicRunner(cfg, args.device, state)
                runner.learn(vec, out, validator, args.validation_interval)
        finally:
            env.close()
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
