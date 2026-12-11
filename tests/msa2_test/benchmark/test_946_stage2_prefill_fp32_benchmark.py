import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2_support import buffers, load_ops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--columns", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    torch.manual_seed(29)
    scores = torch.randn(args.rows, args.columns, device="cuda")
    visible = torch.full((args.rows,), args.columns, dtype=torch.int32, device="cuda")
    ids, lengths, tokens = buffers(args.rows, "cuda")
    ops = load_ops()
    def select():
        ops.stage2_select_out(scores, visible, 1, 9, ids, lengths)
    def expand():
        ops.stage2_expand_out(ids, lengths, tokens)
    for name, operation in [("select", select), ("expand", expand)]:
        for _ in range(args.warmup):
            operation()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.repeat):
            operation()
        end.record()
        end.synchronize()
        print(name, args.rows, args.columns, start.elapsed_time(end)*1000/args.repeat, "us")


if __name__ == "__main__":
    main()
