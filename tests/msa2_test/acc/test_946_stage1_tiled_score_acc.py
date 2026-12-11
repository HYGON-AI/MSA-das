import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage1_decode_cases import fixture, invoke, load_decode


@pytest.mark.parametrize("k4,natural", [(False, False), (True, False), (True, True)])
def test_single_token_ring_boundary(k4, natural):
    op = load_decode()
    single, bulk = fixture(k4, natural), fixture(k4, natural)
    start = 253
    stop = 273
    invoke(op, single, 0, start)
    invoke(op, bulk, 0, start)
    scores, lengths = invoke(op, bulk, start, stop)
    for row in range(start, stop):
        actual, n = invoke(op, single, row, row+1)
        torch.testing.assert_close(actual.cpu(), scores[row-start:row-start+1].cpu(), atol=0, rtol=0)
        assert n.item() == lengths[row-start].item()
    for tensor, expected in zip(single[-3:], bulk[-3:]):
        assert torch.equal(tensor.cpu().view(torch.uint8), expected.cpu().view(torch.uint8))


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("stride", [53, 267])
def test_tiled_prefill_fragment_and_masks(scaled, stride):
    if not hasattr(torch.ops.msa2, "stage1_prefill_score"):
        if os.environ.get("MSA2_STAGE1_LIBRARY"):
            torch.ops.load_library(os.environ["MSA2_STAGE1_LIBRARY"])
        else:
            import msa._msa2
    torch.manual_seed(1028)
    op = torch.ops.msa2.stage1_prefill_score
    dtype = torch.float8_e4m3fn
    q = torch.randn(19,16,128).to(dtype).cuda()
    npage = (stride+7)//8
    k = torch.randn(npage,32,128).to(dtype).cuda()
    s = torch.rand(npage,32).cuda() if scaled else None
    pages = torch.arange(npage-1,-1,-1,dtype=torch.int32)[None]
    pages[0,2] = -1
    pages = pages.cuda()
    request = torch.zeros(19,dtype=torch.int32)
    request[9] = 1
    request = request.cuda()
    pos = ((torch.arange(19,dtype=torch.int32)*23) % stride * 16).cuda()
    pos[-1] = stride*16-1
    pos[4] = -1
    qs = torch.tensor([0.625]).cuda()
    args = (stride,2,3,0.09375,qs)
    result, lengths = op(q,k,s,pages,request,pos,*args)
    for i in range(19):
        single, n = op(q[i:i+1],k,s,pages,request[i:i+1],pos[i:i+1],*args)
        torch.testing.assert_close(result[i].cpu(),single[0].cpu(),rtol=1e-6,atol=1e-6)
        assert lengths[i].item() == n.item()
