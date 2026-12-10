"""Run directly for unprofiled score latency. --iters 1 --warmup 0 for profiling."""
import argparse
import os
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows",type=int,default=256)
    parser.add_argument("--blocks",type=int,default=512)
    parser.add_argument("--iters",type=int,default=30)
    parser.add_argument("--warmup",type=int,default=5)
    args = parser.parse_args()
    torch.ops.load_library(os.environ.get("MSA2_STAGE1_LIBRARY",str(Path("build/libmsa2_stage1_prefill.so").resolve())))
    pages = (args.blocks+7)//8
    def fp8(*shape):
        return torch.randn(*shape,device="cuda").to(torch.float8_e4m3fn)
    q = fp8(args.rows,16,128)
    k = fp8(pages,32,128)
    sf = torch.ones(pages,32,device="cuda")
    table = torch.arange(pages,device="cuda",dtype=torch.int32)[None,:]
    pos = torch.arange(args.rows,device="cuda",dtype=torch.int32)+args.blocks*16-args.rows
    req = torch.zeros_like(pos)
    def run():
        return torch.ops.msa2.stage1_prefill_score(q,k,sf,table,req,pos,args.blocks)
    for _ in range(args.warmup):
        run()
    t0,t1 = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(args.iters):
        run()
    t1.record()
    t1.synchronize()
    print(f"score rows={args.rows} blocks={args.blocks} iters={args.iters} mean_us={1000*t0.elapsed_time(t1)/args.iters:.2f}")


if __name__ == "__main__":
    main()
