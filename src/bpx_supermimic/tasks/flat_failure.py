"""纯平地的硬失败与想象软近似共享直立度门限。"""
import math


def flat_tilt_enabled(cfg):
    """旧快照无字段时关闭，仅对纯平地启用。"""
    return (cfg["task"].get("flat_failure_alignment", False)
            and all(weight == 0.0 for weight in cfg["terrain"]["proportions"][:-1]))


def upright_threshold(tilt_limit):
    """机身 +Z 与世界 +Z 的点积为 cos(倾角)。"""
    return math.cos(tilt_limit)


def upright_failed(upright, minimum_upright):
    return upright < minimum_upright


def flat_tilt_failure(env, minimum_upright):
    """读取仿真器复位前的物理姿态，返回非超时终止掩码。"""
    return upright_failed(-env.scene["robot"].data.projected_gravity_b[:, 2], minimum_upright)
