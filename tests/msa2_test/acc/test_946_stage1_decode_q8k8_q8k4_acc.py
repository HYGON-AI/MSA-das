import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage1_decode_cases import fixture, invoke, load_decode, reference


@pytest.mark.parametrize("k4,natural",[(False,False),(True,False),(True,True)])
def test_cache_bytes_and_score(k4,natural):
    op = load_decode()
    data = fixture(k4,natural)
    end = len(data[0])
    # Build a long prefix, then cross a block boundary in a short MTP chunk.
    invoke(op,data,0,end-3)
    out,lengths = invoke(op,data,end-3,end)
    exp = reference(data,k4)
    torch.testing.assert_close(out[-1,:len(exp)].cpu(),exp,rtol=2e-5,atol=3e-5)
    assert torch.all(out[-1,len(exp):].cpu() == (-1e30 if k4 else -torch.inf))
    assert lengths.tolist()==[17,17,18]
