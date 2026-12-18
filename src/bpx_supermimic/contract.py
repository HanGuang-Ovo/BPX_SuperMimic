"""训练与推理接口。默认参数只供无策略的模型预览，推理必须读取模型元数据。"""
from .config import load_config
from .runtime.joints import DEFAULT, JOINTS, LEGS
from .tasks.rough_env_cfg import ControlCfg

FORMAT = "BPX-SuperMimic-v1-cmd-gyro-gravity-q-dq-action-newest-first"
FRAME, ACTIONS, CRITIC = 45, len(JOINTS), 45 + 3 + 3 + 187
VEL_SCALE = 2.0
KP, KD, LIMIT = ControlCfg.kp, ControlCfg.kd, ControlCfg.torque_limit


def deployment(config):
    return dict(history_length=config["agent"]["history_length"], control=config["control"],
                tilt_limit=config["task"]["tilt_limit"], terrain=config["terrain"],
                joint_names=JOINTS, default_position=DEFAULT)



PREVIEW_SETTINGS = deployment(load_config())
