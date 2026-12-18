"""导出无状态盲走策略，并附上可在另一个 Conda 环境重算的测试向量。"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from bpx_supermimic.algorithms.checkpoint import read_checkpoint
from bpx_supermimic.contract import CRITIC, FORMAT, FRAME, deployment
from bpx_supermimic.modules.actor_critic import Actor
from bpx_supermimic.modules.world_model import WorldModel


class PredictionStep(torch.nn.Module):
    """复用训练的 Actor 和动力学。调用方保留起点高度图，逐步更新位姿与历史。"""

    def __init__(self, actor, state):
        super().__init__()
        self.actor = actor
        self.model = WorldModel(state["config"])
        self.model.load_state_dict(state["model"])

    def forward(self, state, pose, history):
        action = self.actor(history)
        terrain = self.model.terrain(state, pose)
        new, pose, _ = self.model(state, action, pose, terrain)
        return new, pose, torch.cat((new[:, :FRAME], history[:, :-FRAME]), dim=1)


def _export_prediction(agent, state, example, policy, path):
    step = PredictionStep(agent, state).eval()
    inputs = (torch.zeros(1, CRITIC), torch.zeros(1, 4), example[:1])
    buffer = BytesIO()
    torch.onnx.export(
        step, inputs, buffer, opset_version=17, dynamo=False,
        input_names=["state", "pose", "history"], output_names=["next_state", "next_pose", "next_history"],
    )
    graph = onnx.load_model_from_string(buffer.getvalue())
    onnx.helper.set_model_props(graph, {
        "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
        "iteration": str(state["iteration"]),
    })
    onnx.checker.check_model(graph)
    with path.open("xb") as stream:
        stream.write(graph.SerializeToString())
    print(f"第 {state['iteration']} 轮，预测模型 {path}")


@torch.no_grad()
def export(checkpoint, output, *, world_model=False):
    state = read_checkpoint(checkpoint)
    config = state["config"]
    agent = Actor(config).eval()
    agent.load_state_dict(state["actor"])
    example = torch.randn(8, agent.input_dim, generator=torch.Generator().manual_seed(42))
    output.parent.mkdir(parents=True, exist_ok=True)
    vectors = output.with_suffix(".npz")
    prediction = output.with_suffix(".world.onnx")
    existing = world_model and output.is_file()
    if world_model and prediction.exists():
        raise ValueError(f"预测模型已存在，保留原文件 {prediction}")
    if output.suffix != ".onnx" or (not existing and (output.exists() or vectors.exists())):
        raise ValueError("请指定新的 .onnx 文件名，同时保留同名 .npz 的位置")
    buffer = BytesIO()
    torch.onnx.export(
        agent, example[:1], buffer, opset_version=17, dynamo=False,
        input_names=["history"], output_names=["action"],
        dynamic_axes={"history": {0: "batch"}, "action": {0: "batch"}},
    )
    graph = onnx.load_model_from_string(buffer.getvalue())
    onnx.helper.set_model_props(graph, {
        "contract": FORMAT, "iteration": str(state["iteration"]),
        "deployment": json.dumps(deployment(config), allow_nan=False),
    })
    onnx.checker.check_model(graph)
    if existing:
        if output.read_bytes() != graph.SerializeToString():
            raise ValueError("已有策略与本次导出不一致，请用 --out 指定新路径重新导出一对模型")
    else:
        onnx.save(graph, output)
        np.savez(vectors, history=example.numpy(), action=agent(example).numpy())
        print(f"第 {state['iteration']} 轮，策略 {output}，对照向量 {vectors}")
    if world_model:
        _export_prediction(agent, state, example, output, prediction)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--world-model", action="store_true", help="同时导出 MuJoCo 预测用的 .world.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.out or args.checkpoint.with_suffix(".onnx"), world_model=args.world_model)


if __name__ == "__main__":
    main()
