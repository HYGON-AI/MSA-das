import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage1_decode_cases import fixture, invoke, load_decode


@pytest.mark.parametrize("k4",[False,True])
def test_speculative_retry(k4):
    data = fixture(k4)
    op = load_decode()
    invoke(op,data,0,31)
    saved = data[-2].view(torch.uint8).clone()
    invoke(op,data,31,36)
    data[0][31:36].mul_(-1)
    retried,lens = invoke(op,data,31,36)
    clean = fixture(k4)
    clean[0].copy_(data[0])
    baseline,_ = invoke(op,clean,0,36)
    torch.testing.assert_close(retried,baseline[-5:],atol=0,rtol=0)
    torch.testing.assert_close(data[-2].view(torch.uint8),clean[-2].view(torch.uint8))
    page=int(data[3][0,0])
    assert torch.equal(saved[page,:4],data[-2].view(torch.uint8)[page,:4])
    assert lens.tolist()==[2,3,3,3,3]


def test_ragged_and_forced():
    op = load_decode()
    a,b = fixture(),fixture()
    b[0].mul_(-2)
    key,u,q,table,ring,codes,scales = a
    offsets = torch.tensor([0,0,209,209+273],dtype=torch.int32,device="cuda")
    seq = torch.tensor([0,209,273],dtype=torch.int32,device="cuda")
    tbl = torch.cat([table,table,table+3])
    r = ring.repeat(3,1,1)
    c = codes.view(torch.uint8).repeat(2,1,1).view(codes.dtype)
    s = scales.repeat(2,1)
    qs = torch.cat([q[:209].view(torch.uint8),q.view(torch.uint8)]).view(q.dtype)
    both,lens = op(qs.cuda(),torch.cat([key[:209],b[0]]).cuda(),u.cuda(),
                   r,c,s,offsets,seq,tbl,24)
    for i,(data,count) in enumerate([(a,209),(b,273)]):
        expected,v = invoke(op,data,0,count,init=1,local=9)
        start = 209*i
        torch.testing.assert_close(both[start:start+count],expected,atol=0,rtol=0)
        assert torch.equal(lens[start:start+count],v)
    assert torch.isneginf(both[-1,0]) and torch.isneginf(both[-1,9:]).all()
    assert torch.isfinite(both[-1,1:9]).all()

