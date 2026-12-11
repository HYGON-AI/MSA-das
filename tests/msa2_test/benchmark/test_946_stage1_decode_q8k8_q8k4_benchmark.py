import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage1_decode_cases import fixture, load_decode


def benchmark(k4,blocks,warmup,iters):
    data = fixture(k4,blocks=1)
    key,u,q,_,ring,_,_=data
    pages=(blocks+8)//8
    q,key,u=q[:1].cuda(),key[:1].cuda(),u.cuda()
    table=torch.arange(pages,dtype=torch.int32)[None].cuda()
    if k4:
        codes=torch.randint(0,256,(pages,32,64),dtype=torch.uint8).cuda()
        scales=torch.full((pages,2,32,4),0x38,dtype=torch.uint8).cuda()
    else:
        codes=torch.randn(pages,32,128).to(q.dtype).cuda()
        scales=torch.ones(pages,32).cuda()
    meta=lambda x: torch.tensor(x,dtype=torch.int32,device="cuda")
    args=(q,key,u,ring,codes,scales,meta([0,1]),meta([16*blocks+1]),table,8*pages)
    op=load_decode()
    for _ in range(warmup): op(*args)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters): op(*args)
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/iters


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--format",choices=("q8k4","q8k8","both"),default="both")
    parser.add_argument("--blocks",type=int,default=2048)
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--iters",type=int,default=100)
    args=parser.parse_args()
    for fmt in (("q8k8","q8k4") if args.format=="both" else (args.format,)):
        us=benchmark(fmt=="q8k4",args.blocks,args.warmup,args.iters)
        print(f"{fmt}: {us:.3f} us/call (R=1, blocks={args.blocks})",flush=True)
