"""在 Isaac Lab 启动后显式注册，离线训练测试不要求 Gym 或 Kit。"""
TASK_ID = "BPX-Velocity-Rough-SuperMimic-v0"


def register():
    import gymnasium as gym

    if TASK_ID not in gym.registry:
        gym.register(
            id=TASK_ID, entry_point="bpx_supermimic.tasks.rough_env:BPXEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": "bpx_supermimic.tasks.rough_env_cfg:BPXRoughEnvCfg"},
        )
