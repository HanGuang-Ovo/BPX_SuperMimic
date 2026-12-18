"""训练与推理一致的策略关节顺序、动作零位。"""
LEGS = ("fl", "fr", "hl", "hr")
KINDS = ("hip_roll", "hip_pitch", "knee")
# 模型文件按腿排列，策略按关节类型排列。两端都必须显式按名字查找。
JOINTS = tuple(f"{leg}_{kind}_joint" for kind in KINDS for leg in LEGS)
DEFAULT = (0.0,) * 4 + (0.7,) * 4 + (-1.4,) * 4
# URDF 关节限位，按策略顺序排列并减去 DEFAULT 得到相对位置限位。
_LIMITS = {"hip_roll": (-0.8727, 0.8727), "hip_pitch": (-0.7854, 2.60661),
           "knee": (-2.7531, -0.5539)}
_DEFAULT_BY_KIND = {"hip_roll": 0.0, "hip_pitch": 0.7, "knee": -1.4}
LIMIT_LOW = tuple(_LIMITS[kind][0] - _DEFAULT_BY_KIND[kind] for kind in KINDS for _ in LEGS)
LIMIT_HIGH = tuple(_LIMITS[kind][1] - _DEFAULT_BY_KIND[kind] for kind in KINDS for _ in LEGS)
