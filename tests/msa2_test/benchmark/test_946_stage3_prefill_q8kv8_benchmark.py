import argparse
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3_cases import case, operation, reference


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rows",type=int,default=32)
    parser.add_argument("--blocks",type=int,default=128)
    parser.add_argument("--iterations",type=int,default=50)
    ns=parser.parse_args()
    args=[t.cuda() for t in case(ns.blocks,16,True,ns.rows)[0]]
    op=operation()
    for _ in range(5):
        op(*args)
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ns.iterations):
        op(*args)
    end.record()
    end.synchronize()
    print(f"rows={ns.rows} blocks={ns.blocks} mean_us={1000*start.elapsed_time(end)/ns.iterations:.2f}")
