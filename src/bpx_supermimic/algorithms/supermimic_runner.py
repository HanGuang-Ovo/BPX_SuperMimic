"""按采样、动力学拟合、策略更新的顺序迭代。训练核心不导入 Isaac Lab。"""
from copy import deepcopy
import json
import math
from time import perf_counter

import torch

from ..config import validate
from ..contract import FORMAT, FRAME, VEL_SCALE
from ..modules.actor_critic import Actor, Critic
from ..modules.world_model import WorldModel
from ..storage.replay_buffer import ReplayBuffer
from ..tasks.flat_failure import upright_failed, upright_threshold
from ..tasks.obs_contract import GRAVITY, VELOCITY
from .differentiable_rewards import TrackingReward
from .policy_learner import improve
from .wm_learner import fit_model


class SuperMimicRunner:
    def __init__(self, cfg, device, checkpoint=None):
        validate(cfg)
        self.cfg = cfg
        self.agent = cfg["agent"]
        self.actor = Actor(cfg).to(device)
        self.critic = Critic(cfg).to(device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.model = WorldModel(cfg).to(device)
        self.reward = TrackingReward(cfg).to(device)
        self.networks = dict(actor=self.actor, critic=self.critic, model=self.model, target=self.target)
        self.optimizers = {
            key: torch.optim.Adam(self.networks[key].parameters(), lr=self.agent[key + "_lr"])
            for key in ("actor", "critic", "model")
        }
        self.iteration = 0
        if checkpoint is not None:
            for key, module in self.networks.items():
                module.load_state_dict(checkpoint[key])
            for key, optimizer in self.optimizers.items():
                optimizer.load_state_dict(checkpoint["optimizers"][key])
            self.iteration = checkpoint["iteration"]
            torch.set_rng_state(checkpoint["rng"])
            if checkpoint.get("cuda_rng") is not None and str(device).startswith("cuda"):
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)

    def save(self, path, base):
        state = dict(format=FORMAT, iteration=self.iteration, config=self.cfg,
                     levels=base.scene.terrain.terrain_levels, rng=torch.get_rng_state(),
                     optimizers={k: opt.state_dict() for k, opt in self.optimizers.items()})
        state.update({k: net.state_dict() for k, net in self.networks.items()})
        device = state["levels"].device
        if device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(device)
        if base.grid_command is not None:
            state["grid"] = base.grid_command.grid.state_dict()
        with path.open("xb") as stream:
            torch.save(state, stream)

    @torch.no_grad()
    def collect(self, env, buffer, steps):
        ctrl = self.cfg["control"]
        tilt_threshold = upright_threshold(self.cfg["task"]["tilt_limit"])
        metrics = []
        powers = []
        phases = []
        obs_norm = getattr(self.actor, "obs_norm", None)
        for _ in range(steps):
            history, state = env.history, env.state
            if obs_norm is not None:
                obs_norm.update(history.reshape(-1, FRAME))
            action = self.actor(history)
            near_limit = (action.abs() >= self.agent["action_bound"] * 0.95).float().mean()
            action.add_(torch.randn_like(action) * self.agent["exploration_std"])
            action.clamp_(-ctrl["action_clip"], ctrl["action_clip"])
            if self.reward.energy is not None:
                torque = self.reward.pd_torque(state, action)
                powers.append(self.reward.mechanical_power(state, torque).mean())
            phase = None
            if buffer.phase is not None:
                phase = env.env.unwrapped.grid_command.dynamic.phase.clone()
                phases.append(phase)
            target, done, reward, terminated = env.step(action)
            terrain = None
            if buffer.next_terrain is not None:
                terrain = self.model.terrain(target, target.new_zeros(len(target), 4))
            buffer.add(history, state, action, target, done, terminated, terrain, phase)
            velocity = target[:, VELOCITY] / VEL_SCALE
            cmd = state[:, :3] / state.new_tensor(ctrl["cmd_scale"])
            xy = (velocity[:, :2] - cmd[:, :2]).square().sum(1)
            yaw = (target[:, 5] / ctrl["gyro_scale"] - cmd[:, 2]).square()
            tilt = upright_failed(-target[:, GRAVITY][:, 2], tilt_threshold).float().mean()
            metrics.append(torch.stack((reward.mean(), terminated.float().mean(),
                                        xy.mean(), yaw.mean(), near_limit, tilt)))
        score, falls, xy, yaw, saturation, tilt = torch.stack(metrics).mean(0)
        result = {"lab/action_saturation": saturation, "lab/step_reward": score, "lab/termination_rate": falls,
                  "lab/tilt_exceed_rate": tilt, "lab/xy_rmse": xy.sqrt(), "lab/yaw_rmse": yaw.sqrt()}
        if powers:
            result["lab/pd_power_w"] = torch.stack(powers).mean()
        if phases:
            from ..tasks.mdp.dynamic_commands import PHASE_NAMES
            tags = torch.stack(phases)
            for i, name in enumerate(PHASE_NAMES):
                result[f"command/{name}_fraction"] = (tags == i).float().mean()
        return result

    def update(self, buffer):
        agent = self.agent
        metrics = {}
        for _ in range(agent["model_updates"]):
            values = fit_model(self.model, buffer, self.optimizers["model"], agent)
            for key, value in values.items():
                metrics[key] = metrics.get(key, 0.) + value / agent["model_updates"]
        active = self.iteration >= agent.get("wm_only_iters", 0)
        metrics["training/policy_active"] = float(active)
        for _ in range(agent["policy_updates"] if active else 0):
            values = improve(self.actor, self.critic, self.model, self.target, self.reward,
                             buffer, self.optimizers, agent)
            for key, value in values.items():
                metrics[key] = metrics.get(key, 0.) + value / agent["policy_updates"]
        self.iteration += 1
        return metrics

    def set_learning_rates(self, iteration):
        """新实验使用余弦退火和 actor 线性升温；旧配置缺少字段时保持常数学习率。"""
        agent = self.agent
        decay = agent.get("lr_decay_iters", 0)
        scale = 1.0
        if decay:
            progress = min(max(iteration, 0) / decay, 1.0)
            final = agent.get("lr_final_frac", 0.03)
            scale = final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress))
        ramp_iters = agent.get("actor_ramp_iters", 0)
        actor_scale = 1.0
        if ramp_iters:
            start = agent.get("wm_only_iters", 0)
            actor_scale = min(1.0, max(0.0, (iteration - start + 1) / ramp_iters))
        for key in ("actor", "critic", "model"):
            lr = agent[key + "_lr"] * scale * (actor_scale if key == "actor" else 1.0)
            for group in self.optimizers[key].param_groups:
                group["lr"] = lr
        return scale, actor_scale

    def learn(self, env, output, validator=None, validation_interval=20):
        from torch.utils.tensorboard import SummaryWriter

        run, base = self.cfg["training"], env.env.unwrapped
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(self.cfg, indent=2, ensure_ascii=False))
        if validator is not None:
            metadata = dict(sha256=validator.sha256, interval=validation_interval,
                            sources=validator.bank["source_names"], terrains=validator.bank["terrain_names"])
            (output / "validation.json").write_text(json.dumps(metadata, indent=2))
        env.reset()
        dynamic = base.grid_command.dynamic if base.grid_command is not None else None
        buffer = ReplayBuffer(self.agent["buffer_steps"], env.history,
                              real_targets=self.agent.get("real_critic_weight", 0.) > 0,
                              brake_weight=dynamic.cfg["model_weight"] if dynamic is not None else None)
        self.collect(env, buffer, self.agent["warmup_steps"])
        end = self.iteration + run["iterations"]
        with SummaryWriter(str(output)) as writer, (output / "metrics.jsonl").open("x") as log:
            while self.iteration < end:
                start = perf_counter()
                lr_scale, actor_lr_scale = self.set_learning_rates(self.iteration)
                metrics = self.collect(env, buffer, run["steps"])
                metrics.update(self.update(buffer))
                metrics["training/lr_scale"] = lr_scale
                metrics["training/actor_lr_scale"] = actor_lr_scale
                metrics["lab/terrain_level"] = base.scene.terrain.terrain_levels.float().mean()
                course = base.terrain_progress.take_metrics()
                metrics.update({"lab/" + key: value for key, value in course.items()})
                if base.grid_command is not None:
                    metrics["lab/grid_cells"] = base.grid_command.grid.num_activated
                if validator is not None and (self.iteration % validation_interval == 0 or self.iteration == end):
                    metrics.update(validator.evaluate(self.model, self.reward))
                values = {k: float(v) for k, v in metrics.items()}
                values["time/iteration_s"] = perf_counter() - start
                print(json.dumps(dict(iteration=self.iteration, **values), allow_nan=False), file=log, flush=True)
                for key, value in values.items():
                    writer.add_scalar(key, value, self.iteration)
                stage = f"想象回报 {values['policy/return']:.2f}" if "policy/return" in values else "仅训练世界模型"
                print(f"第 {self.iteration}/{end} 轮  模型损失 {values['model/loss']:.4f}  "
                      f"{stage}  平面误差 {values['lab/xy_rmse']:.3f} m/s  "
                      f"终止比例 {values['lab/termination_rate']:.2%}  耗时 {values['time/iteration_s']:.2f}s")
                if self.iteration % run["save_every"] == 0 or self.iteration == end:
                    self.save(output / f"model_{self.iteration}.pt", base)
                    writer.flush()
