"""分离交给策略的复位帧和交给世界模型的物理末帧。"""
import torch

from ..contract import CRITIC, FRAME
from ..storage.history_buffer import push


class BPXVecEnv:
    def __init__(self, env, cfg):
        self.env = env
        self.window = cfg["agent"]["history_length"] * FRAME
        self.limit = cfg["control"]["action_clip"]
        self.seed = cfg["training"]["seed"]

    @torch.no_grad()
    def reset(self):
        obs, _ = self.env.reset(seed=self.seed)
        frame = obs["policy"]
        self.state = obs["critic"].clone()
        if self.state.shape != (len(frame), CRITIC) or frame.shape[1] != FRAME:
            raise ValueError("训练观测维度不匹配")
        self.history = push(frame.new_zeros(len(frame), self.window), frame)
        return self.history

    @torch.no_grad()
    def step(self, action):
        obs, reward, terminated, timeout, info = self.env.step(action.clamp(-self.limit, self.limit))
        done = (terminated | timeout).clone()
        self.history = push(self.history, obs["policy"], done)
        self.state = obs["critic"].clone()
        target = self.state.clone()
        if info["terminal"] is not None:
            ids, last = info["terminal"]
            target[ids] = last
        return target, done, reward, terminated
