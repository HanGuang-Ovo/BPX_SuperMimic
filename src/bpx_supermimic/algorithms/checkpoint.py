"""断点包含网络、优化器、课程和参数。经验池及仿真状态在续训时重新建立。"""
import torch

from ..config import validate
from ..contract import FORMAT


def read_checkpoint(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state.get("format") != FORMAT:
        raise ValueError("请提供本工程的完整训练断点")
    validate(state["config"])
    return state


def restore_course(base, state):
    if base.grid_command is not None and "grid" in state:
        base.grid_command.grid.load_state_dict(state["grid"])
    terrain = base.scene.terrain
    levels = state["levels"].to(base.device)
    if levels.shape == terrain.terrain_levels.shape and state["config"]["terrain"] == base.cfg.settings["terrain"]:
        terrain.terrain_levels.copy_(levels)
        terrain.env_origins[:] = terrain.terrain_origins[levels, terrain.terrain_types]
    else:
        print("地形配置或并行数改变，重置地形等级")
