"""Decode latency and logical payload throughput for three chained gfx946 stages."""
from statistics import median
import argparse
import csv
import sys
import torch
import msa._msa2


@torch.inference_mode()
def measure(batch, kv_len, splits, repeats):
    torch.manual_seed(42)
    pages = (kv_len + 127) // 128
    stride = pages * 8
    dtype = torch.float8_e4m3fn
    def fp8(*shape):
        return torch.randint(-2, 3, shape, device="cuda", dtype=torch.int8).to(dtype)
    def ints(n):
        return torch.arange(n, device="cuda", dtype=torch.int32)
    key = torch.ones(batch, 128, device="cuda", dtype=torch.bfloat16)
    ring = torch.ones(batch, 32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.zeros_like(key[0])
    index_q = fp8(batch, 16, 128)
    q = fp8(batch, 128, 256)
    centers = fp8(batch * pages, 32, 128)
    scales = torch.ones(batch * pages, 32, device="cuda")
    kv = fp8(batch * pages, 128, 256)
    req = ints(batch)
    seq = torch.full_like(req, kv_len)
    pos = seq - 1
    cu = ints(batch + 1)
    table = ints(batch * pages).reshape(batch, pages)
    ids = torch.empty((batch, 128), dtype=torch.int32, device="cuda")
    lens = torch.empty_like(seq)
    tokens = torch.empty((batch, 2048), dtype=torch.int32, device="cuda")
    ops = torch.ops.msa2
    def call(marks=None):
        score, visible = ops.stage1_decode(index_q, key, weights, ring, centers, scales,
                                           cu, seq, table, stride)
        if marks: marks[1].record()
        ops.stage2_select_out(score, visible, 1, 9, ids, lens)
        ops.stage2_expand_out(ids, lens, tokens)
        if marks: marks[2].record()
        return ops.stage3_decode_q8kv8(q, kv, tokens, lens, req, pos, seq, table, 1/16, splits)

    out, lse = call()
    assert torch.isfinite(out.cpu()).all() and torch.isfinite(lse.cpu()).all()
    assert torch.equal(lens.cpu(), torch.full((batch,), min(128, (kv_len+15)//16), dtype=torch.int32))
    for _ in range(4): call()
    samples = []
    for detail in (False, True):
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(4 if detail else 2)]
                  for _ in range(repeats)]
        for row in events:
            for e in row: e.record()
        torch.cuda.synchronize()
        for row in events:
            row[0].record()
            call(row if detail else None)
            row[-1].record()
        events[-1][-1].synchronize()
        samples.extend(median(row[j].elapsed_time(row[j+1])*1000 for row in events)
                       for j in range(len(events[0])-1))
    total, s1, s2, s3 = samples
    blocks = (kv_len+15)//16
    retained = min(128, blocks)*16 - (16*blocks-kv_len)
    # Count unique logical payloads, independent of hardware cache traffic.
    center_bytes = batch * max(0,blocks-10)*4*(128+4)
    kv_bytes = batch * retained * 256
    return (batch,kv_len,splits,total,s1,s2,s3,center_bytes/s1/1e3,kv_bytes/s3/1e3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=12)
    p.add_argument("--splits",type=int,nargs="+",default=[1,4,8])
    p.add_argument("--output",required=True)
    args = p.parse_args()
    with open(args.output, "x", newline="") as output:
        csvout = csv.writer(output)
        csvout.writerow(("batch","kv","splits","e2e_us","s1_us","s2_us","s3_us","s1_centers_GBs","s3_kv_GBs"))
        for b,kv in ((1,8192),(1,524288),(16,32768),(64,32768)):
            for s in args.splits:
                result = measure(b,kv,s,args.repeats)
                csvout.writerow(result)
                output.flush()
                print(result,flush=True)
