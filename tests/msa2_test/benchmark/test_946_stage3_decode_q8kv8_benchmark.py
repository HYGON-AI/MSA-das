"""Time the complete public decode op, including combine for S>1."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_decode_cases import inputs, load_ops


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--blocks", type=int, choices=range(1, 129), default=128)
    parser.add_argument("--splits", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--paged", action="store_true")
    args = parser.parse_args()
    load_ops()
    tensors, _ = inputs([args.blocks] * args.rows, args.paged)
    for _ in range(5):
        torch.ops.msa2.stage3_decode_q8kv8(*tensors, 0.0625, args.splits)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        torch.ops.msa2.stage3_decode_q8kv8(*tensors, 0.0625, args.splits)
    end.record()
    end.synchronize()
    print(f"rows={args.rows} blocks={args.blocks} splits={args.splits} paged={args.paged} "
          f"decode_us={1000 * start.elapsed_time(end) / args.iters:.2f}")
