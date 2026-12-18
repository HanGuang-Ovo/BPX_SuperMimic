"""在同一组固定轨迹上比较 BPX 世界模型断点，无需启动 Isaac Lab。"""
import argparse
import json
from pathlib import Path

import torch

from bpx_supermimic.algorithms.checkpoint import read_checkpoint
from bpx_supermimic.algorithms.differentiable_rewards import TrackingReward
from bpx_supermimic.algorithms.wm_validator import WorldModelValidator
from bpx_supermimic.modules.world_model import WorldModel
from bpx_supermimic.storage.validation_dataset import signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("报告已存在，请指定新文件名")
    validator = None
    results = []
    for path in args.checkpoints:
        checkpoint = read_checkpoint(path)
        cfg = checkpoint["config"]
        if validator is None:
            validator = WorldModelValidator(args.data, cfg, args.batch_size)
            reward = TrackingReward(cfg).to(args.device)
        if signature(cfg) != validator.bank["signature"]:
            raise ValueError(f"{path} 的控制参数不匹配")
        model = WorldModel(cfg).to(args.device)
        model.load_state_dict(checkpoint["model"])
        metrics = validator.evaluate(model, reward)
        results.append(dict(path=str(path), iteration=checkpoint["iteration"], metrics=metrics))
        print(path, f"loss={metrics['validation/loss']:.5f} xy={metrics['validation/xy_rmse']:.4f} m/s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(dict(dataset=str(args.data), sha256=validator.sha256,
                       reward_reference=str(args.checkpoints[0]), results=sorted(results, key=lambda r: r["iteration"])),
                  stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
