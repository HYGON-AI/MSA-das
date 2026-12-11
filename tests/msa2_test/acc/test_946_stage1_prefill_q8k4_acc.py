import os
from pathlib import Path
import torch


def test_all_finite_code_scale_pairs():
    torch.ops.load_library(os.environ.get("MSA2_STAGE1_LIBRARY", str(Path("build/libmsa2_stage1_prefill.so").resolve())))
    fp8 = torch.float8_e4m3fn
    scales = torch.arange(256).byte().reshape(1,32,8)
    scales[(scales&127)==127] = 0
    codes = torch.arange(16).repeat(1,32,8,1)
    packed = (codes[...,::2] | (codes[...,1::2]<<4)).byte().view(1,32,64).cuda()
    tasks = torch.arange(8).repeat(2,1).T.contiguous().cuda()
    want = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])[codes&7]
    want = torch.where((codes&8)!=0,-want,want)*scales.view(fp8).float()[...,None]
    want = want.half().float().clamp(-448,448).to(fp8).view(torch.uint8).reshape(1,32,128)
    out = torch.empty_like(want,device="cuda").view(fp8)
    torch.ops.msa2.stage1_expand_k4(packed,scales.cuda(),tasks,out,False)
    assert torch.equal(out.cpu().view(torch.uint8),want)
