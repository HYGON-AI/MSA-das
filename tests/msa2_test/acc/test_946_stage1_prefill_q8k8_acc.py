import math
import os
from pathlib import Path
import pytest
import torch

FP8 = torch.float8_e4m3fn


@pytest.fixture(scope="module")
def ops():
    torch.ops.load_library(os.environ.get("MSA2_STAGE1_LIBRARY", str(Path("build/libmsa2_stage1_prefill.so").resolve())))
    return torch.ops.msa2


@pytest.mark.parametrize("mode", ["q8k8","q8k4_split","q8k4_natural"])
def test_pool_cache_and_scores(ops,mode):
    torch.manual_seed(8137)
    blocks = 26
    x = torch.randn(blocks,4,4,128).bfloat16()
    x[0].zero_()
    u = torch.randn(128).bfloat16()
    w = (x.float().matmul(u.float()) / math.sqrt(128)).softmax(-1)
    centers = (x.float()*w.unsqueeze(-1)).sum(2).bfloat16().float()
    pages = torch.tensor([[2,0,3,1]],dtype=torch.int32)
    b = torch.arange(blocks)
    dst = pages.long()[0,b//8]*8+b%8
    tasks = torch.stack((b*16,dst),dim=1).cuda()
    split = mode.endswith("split")
    k4 = mode.startswith("q8k4")
    k = torch.empty(4,32,64 if k4 else 128,device="cuda",dtype=torch.uint8 if k4 else FP8)
    sf_shape = (4,2,32,4) if split else (4,32,8) if k4 else (4,32)
    sf = torch.empty(sf_shape,device="cuda",dtype=torch.uint8 if k4 else torch.float32)
    ops.stage1_compress(x.view(-1,128).cuda(),u.cuda(),tasks,k,sf,split)
    if k4:
        cg = centers.reshape(blocks,4,8,16)
        scale = (cg.abs().amax(-1)*(1/6)).clamp(max=448).to(FP8)
        actual_sf = sf.cpu()
        if split:
            actual_sf = actual_sf.permute(0,2,1,3).contiguous()
        assert torch.equal(actual_sf.reshape(-1,4,8)[dst],scale.view(torch.uint8))
        levels = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
        # Nearest representable level; choose even code on exact ties.
        distances = (cg.abs()[...,None] - scale.float()[...,None,None]*levels).abs()
        nearest = distances.amin(-1,keepdim=True)
        idx = torch.arange(8)
        priorities = ((idx%2)*8+idx).expand_as(distances)
        codes = priorities.masked_fill(distances!=nearest,99).argmin(-1)
        codes = torch.where(scale.float().unsqueeze(-1)==0,0,codes+(cg.signbit().long()<<3))
        packed = (codes[...,::2] | (codes[...,1::2]<<4)).reshape(blocks,4,64)
        assert torch.equal(k.cpu().reshape(-1,4,64)[dst],packed.byte())
        expected = (levels[codes&7]*torch.where((codes&8)!=0,-1.,1.)*scale.float()[...,None]).half().float()
        expected = expected.reshape(blocks,4,128).clamp(-448,448).to(FP8)
        wk = torch.empty(4,32,128,device="cuda",dtype=FP8)
        ops.stage1_expand_k4(k,sf,torch.stack((dst,dst),1).cuda(),wk,split)
        actual_bytes = wk.cpu().view(torch.uint8).reshape(-1,4,128)[dst]
        want = expected.view(torch.uint8)
        bad = (actual_bytes != want).nonzero()
        if len(bad):
            i,j,d = bad[0].tolist()
            pytest.fail(f"{len(bad)} K4 decode bytes differ; code={codes.reshape(blocks,4,128)[i,j,d]} "
                        f"sf={scale.view(torch.uint8)[i,j,d//16]} actual={actual_bytes[i,j,d]} expected={want[i,j,d]}")
        k, sf, factors = wk, None, torch.ones(blocks,4)
    else:
        peak = centers.abs().amax(-1)
        factors = torch.where(peak==0,1.,(peak/448).clamp_min(torch.finfo(torch.float32).tiny))
        expected = (centers/factors[...,None]).clamp(-448,448).to(FP8)
        torch.testing.assert_close(sf.cpu().reshape(-1,4)[dst],factors,rtol=0,atol=0)
        assert torch.equal(k.cpu().view(torch.uint8).reshape(-1,4,128)[dst],expected.view(torch.uint8))
    q = torch.randn(7,16,128).to(FP8)
    pos = torch.tensor([0,15,16,31,160,319,415],dtype=torch.int32)
    score,lengths = ops.stage1_prefill_score(q.cuda(),k,sf,pages.cuda(),torch.zeros_like(pos).cuda(),pos.cuda(),35,1,9)
    torch.testing.assert_close(lengths.cpu(),pos//16+1)
    ref = (torch.einsum("rhd,bcd->rhbc",q.float(),expected.float()).amax(1)*factors).amax(-1)
    ref *= (128**-.5)*math.log2(math.e)
    result = torch.full((len(pos),35), -1e30 if k4 else -math.inf)
    for r,position in enumerate(pos):
        end = int(position)//16+1-9
        if end>1: result[r,1:end] = ref[r,1:end]
    torch.testing.assert_close(score.cpu(),result,rtol=1e-5,atol=2e-5)
