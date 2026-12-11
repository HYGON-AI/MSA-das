import importlib.util
import os
from pathlib import Path
import torch
import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("stage1", ROOT / "msa/msa2_stage1_prefill.py")
stage1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage1)


def test_chunk_tail_and_unwritten_blocks():
    torch.ops.load_library(os.environ.get("MSA2_STAGE1_LIBRARY",str(ROOT/"build/libmsa2_stage1_prefill.so")))
    device = "cuda"
    def ints(x):
        return torch.tensor(x,device=device,dtype=torch.int32)
    # Request zero retains six tokens of an incomplete block in the input;
    # request one ends on a partial block and writes no centers.
    tasks = stage1.compression_tasks(ints([0,34,37]), ints([22,0]), ints([50,3]),
                                     ints([[1],[0]]), 2)
    assert tasks.tolist() == [[0,9],[16,10],[-1,-1],[-1,-1]]
    raw = torch.ones(37,128,device=device,dtype=torch.bfloat16)
    u = torch.zeros_like(raw[0])
    k = torch.zeros(2,32,128,device=device,dtype=torch.uint8).view(torch.float8_e4m3fn)
    sf = torch.full((2,32),-1.,device=device)
    torch.ops.msa2.stage1_compress(raw,u,tasks,k,sf)
    expected = torch.full((2,32),-1.)
    expected[1,4:12] = 1./448
    torch.testing.assert_close(sf.cpu(),expected,rtol=0,atol=0)
    req,pos = stage1.score_rows(ints([0,0,3,4]),ints([0,20,7]),1,3)
    assert req.tolist()==[1,1,2] and pos.tolist()==[18,19,6]
    q = k.reshape(-1,16,128)[:0]
    scores,lengths = torch.ops.msa2.stage1_prefill_score(q,k,sf,ints([[1],[0]]),req[:0],pos[:0],8)
    assert scores.shape==(0,8) and lengths.numel()==0


@pytest.mark.parametrize("packed",[False,True])
def test_score_windows(packed):
    torch.ops.load_library(os.environ.get("MSA2_STAGE1_LIBRARY",str(ROOT/"build/libmsa2_stage1_prefill.so")))
    def ints(values):
        return torch.tensor(values,device="cuda",dtype=torch.int32)
    torch.manual_seed(317)
    accepted, ends = ints([156,5]), ints([161,7])
    # Request 0 has nine accepted full blocks. Only block 9 completes.
    raw = torch.randn(24,128,device="cuda",dtype=torch.bfloat16)
    pages, work_pages = ints([[1,0],[2,-1]]), ints([[0,1],[2,-1]])
    writes = stage1.compression_tasks(ints([0,17,24]),accepted,ends,pages,1)
    assert writes.tolist()==[[0,1],[-1,-1]]
    sf = torch.full((3,2,32,4),56,device="cuda",dtype=torch.uint8) if packed else torch.ones(3,32,device="cuda")
    k = torch.full((3,32,64 if packed else 128),0x22,device="cuda",dtype=torch.uint8)
    if not packed: k=k.view(torch.float8_e4m3fn)
    q = torch.randn(7,16,128,device="cuda").to(torch.float8_e4m3fn)
    u = torch.zeros(128,device="cuda",dtype=torch.bfloat16)
    options = dict(init=0,recent=1)
    if packed:
        options.update(workspace=torch.empty(3,32,128,device="cuda",dtype=q.dtype),
                       workspace_pages=work_pages, conversions=stage1.expansion_tasks(ends,pages,work_pages))
    def run(window):
        parts=list(stage1.prefill_score_windows(q,raw,u,writes,k,sf,pages,ints([0,5,7]),ends,12,window,**options))
        return torch.cat([s for _,s,_ in parts]),torch.cat([v for _,_,v in parts])
    a,la=run(3)
    b,lb=run(7)
    assert la.tolist()==lb.tolist()==[10,10,10,10,11,1,1]
    torch.testing.assert_close(a,b,atol=0,rtol=0)
