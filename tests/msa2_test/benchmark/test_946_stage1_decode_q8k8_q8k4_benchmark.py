import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage1_decode_cases import fixture, load_decode


def benchmark(k4,blocks=2048):
    data = fixture(k4,blocks=1)
    key,u,q,_,ring,_,_=data
    pages=(blocks+8)//8
    q,key,u=q[:1].cuda(),key[:1].cuda(),u.cuda()
    table=torch.arange(pages,dtype=torch.int32,device="cuda")[None]
    codes=torch.zeros(pages,32,64 if k4 else 128,dtype=torch.uint8 if k4 else q.dtype,device="cuda")
    scales=torch.ones((pages,2,32,4) if k4 else (pages,32),dtype=torch.uint8 if k4 else torch.float32,device="cuda")
    meta=lambda x: torch.tensor(x,dtype=torch.int32,device="cuda")
    args=(q,key,u,ring,codes,scales,meta([0,1]),meta([16*blocks+1]),table,8*pages)
    op=load_decode()
    for _ in range(10): op(*args)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(100): op(*args)
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*10


if __name__=="__main__":
    for k4 in (False,True):
        print("K4" if k4 else "K8",benchmark(k4),"us/call (R=1, blocks=2048)")

