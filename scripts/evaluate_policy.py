"""跨地形评测 ONNX。用完整时长统计前进量，单独报告提前终止和是否到达地形。"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bpx_supermimic.runtime.policy import load_policy, verify
from bpx_supermimic.sim2sim.cli import _parse_args
from bpx_supermimic.sim2sim.config import TERRAINS
from bpx_supermimic.sim2sim.runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--terrains", nargs="+", choices=TERRAINS, default=TERRAINS[:-1])
    parser.add_argument("--seconds", type=float, default=8.)
    parser.add_argument("--difficulty", type=float, default=0.3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--command", type=float, nargs=3, default=[0.5, 0., 0.])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out 需要新的文件名")
    session = load_policy(args.policy)
    results = []
    for terrain in args.terrains:
        for seed in args.seeds:
            _, options = _parse_args([
                str(args.policy), "--direct-policy", "--no-realtime", "--no-viewer", "--terrain", terrain,
                "--difficulty", str(args.difficulty), "--seconds", str(args.seconds), "--seed", str(seed),
                "--command", *map(str, args.command),
            ])
            row = run(options, session)
            row.update(seed=seed, difficulty=args.difficulty,
                       reached_entry=(row["max_x_m"] >= 1.0 if terrain not in ("flat", "mixed") else None))
            results.append(row)
            print(f"{terrain:12} {seed:5}  {row['status']:12}  x={row['x_m']:.3f} m  "
                  f"平面 RMSE={math.hypot(*row['rmse'][:2]):.3f} m/s  偏航 RMSE={row['rmse'][2]:.3f} rad/s")
    report = dict(policy=str(args.policy), requested_seconds=args.seconds, results=results)
    if args.policy.with_suffix(".npz").is_file():
        report["max_abs_error"] = verify(session, args.policy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
