import math
import os
from pathlib import Path

import torch

F8 = torch.float8_e4m3fn


def load_decode():
    if os.environ.get("MSA2_DECODE_SO"):
        torch.ops.load_library(os.environ["MSA2_DECODE_SO"])
    else:
        import msa  # package build registers the operators
    return torch.ops.msa2.stage1_decode


def fixture(k4=False, natural=False, blocks=17):
    torch.manual_seed(917)
    end = blocks * 16 + 1
    key = torch.randn(end, 128).bfloat16()
    u = torch.randn(128).bfloat16()
    q = torch.randn(end, 16, 128).to(F8)
    pages = (blocks + 8) // 8
    table = torch.arange(pages-1, -1, -1, dtype=torch.int32)[None].cuda()
    dev = dict(device="cuda")
    ring = torch.zeros(1, 32, 128, dtype=torch.bfloat16, **dev)
    codes = torch.zeros(pages, 32, 64 if k4 else 128,
                        dtype=torch.uint8 if k4 else F8, **dev)
    shape = (pages,32,8) if natural else (pages,2,32,4)
    scales = torch.zeros(shape if k4 else (pages,32),
                         dtype=torch.uint8 if k4 else torch.float32, **dev)
    return key, u, q, table, ring, codes, scales


def invoke(op, data, start, end, init=0, local=1):
    key, u, q, table, ring, codes, scales = data
    metadata = lambda a: torch.tensor(a, dtype=torch.int32, device="cuda")
    return op(q[start:end].cuda(), key[start:end].cuda(), u.cuda(), ring, codes,
              scales, metadata([0,end-start]), metadata([end]), table,
              table.numel()*8, init, local)


def reference(data, k4):
    key,u,q,table,ring,codes,scales = data
    x = key[:-1].float().view(-1,4,128)
    w = torch.softmax((x*u.float()).sum(-1)/math.sqrt(128),dim=-1)
    center = (w[:,:,None]*x).sum(1).bfloat16().float()
    n = center.shape[0]
    indices = table.cpu()[0,torch.arange(n)//32].long()
    row = torch.arange(n)%32
    got_codes = codes.view(torch.uint8).cpu()[indices,row]
    if k4:
        g = center.view(n,8,16)
        sf = (g.abs().amax(-1)*(1/6)).clamp(max=448).to(F8)
        s = sf.float().unsqueeze(-1)
        thresholds = torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.])
        boundary = s.unsqueeze(-1)*thresholds
        mag = g.abs().unsqueeze(-1)
        high = (mag>boundary) | ((mag==boundary) & (torch.arange(7)%2==1))
        nibble = torch.where(s==0,0,high.sum(-1) | (torch.signbit(g).long()<<3))
        packed = (nibble[...,::2] | nibble[...,1::2]<<4).reshape(n,64).byte()
        physical = scales.cpu()
        if physical.ndim==4:
            physical=physical.permute(0,2,1,3).reshape(-1,32,8)
        torch.testing.assert_close(physical[indices,row],sf.view(torch.uint8),atol=0,rtol=0)
        torch.testing.assert_close(got_codes,packed,atol=0,rtol=0)
        vals = torch.tensor([0,.5,1,1.5,2,3,4,6.])
        k = (vals[nibble&7]*torch.where(nibble<8,1.,-1.)*s).half().float()
        k = k.clamp(-448,448).to(F8).float().view(n,128)
        scale = 1.
    else:
        peak = center.abs().amax(-1)
        scale = torch.where(peak==0,1.,(peak/448).clamp_min(torch.finfo(torch.float32).tiny))
        k = (center/scale[:,None]).clamp(-448,448).to(F8)
        torch.testing.assert_close(got_codes,k.view(torch.uint8),atol=0,rtol=0)
        torch.testing.assert_close(scales.cpu()[indices,row],scale,atol=0,rtol=0)
        k = k.float()
    return (((q[-1].float() @ k.T).amax(0)*scale).view(-1,4).amax(-1)
            * (math.log2(math.e)/math.sqrt(128)))

