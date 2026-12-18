"""在 Isaac Lab 自动复位前保存末帧，供动力学模型监督。"""
from isaaclab.envs import ManagerBasedRLEnv

from .mdp.events import disturbance
from .mdp.reward_guard import floor_step_reward, guard_rewards
from .terrain_progress import TerrainProgress, sample_forward


class BPXEnv(ManagerBasedRLEnv):
    terminal = None

    def load_managers(self):
        super().load_managers()
        self.terrain_progress = TerrainProgress(self.scene.terrain, self.step_dt)
        self.grid_command = None
        if self.cfg.settings["task"]["command_grid"] is not None:
            self.grid_command = self.command_manager.get_term("base_velocity")
        self.reward_manager = guard_rewards(self.reward_manager)

    def step(self, action):
        self.terminal = None
        obs, reward, terminated, truncated, extras = super().step(action)
        extras["terminal"] = self.terminal
        reward = floor_step_reward(reward, self.cfg.settings["rewards"]["minimum_step_reward"])
        return obs, reward, terminated, truncated, extras

    def _reset_idx(self, env_ids):
        if self.common_step_counter > 0:
            final = self.observation_manager.compute_group("critic")
            self.terminal = (env_ids, final[env_ids].clone())
        disturbance(self)[env_ids] = 0
        super()._reset_idx(env_ids)
        # Lab 在父类复位中切换地形行，必须等级别确定后才更新楼梯几何。
        self.terrain_progress.update_stairs(env_ids, self.scene.terrain.terrain_levels)

        # 手动 reset 在首次观测前不调用 command_manager.compute，站立指令需立即生效。
        if self.grid_command is None:
            velocity = self.command_manager.get_term("base_velocity")
            standing = velocity.is_standing_env[env_ids]
            command = velocity.command[env_ids].masked_fill(standing[:, None], 0.0)
            velocity.command[env_ids] = sample_forward(
                command, standing, self.terrain_progress.stairs[env_ids], self.cfg.settings["task"],
                flat=self.terrain_progress.flat[env_ids],
            )
        # Lab 随后会写入执行器延迟队列。零动作对应默认角，不能沿用上回合的目标。
        robot = self.scene["robot"]
        robot.set_joint_position_target(robot.data.default_joint_pos[env_ids], env_ids=env_ids)
