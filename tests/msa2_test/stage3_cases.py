import math
import os
from pathlib import Path

import torch

F8 = torch.float8_e4m3fn


def operation():
    if not hasattr(torch.ops.msa2, "stage3_q8kv8"):
        torch.ops.load_library(os.environ.get("MSA2_STAGE3_LIBRARY", str(Path("build/msa2_stage3.so").resolve())))
    return torch.ops.msa2.stage3_q8kv8


def case(blocks, local_valid, paged, rows=1):
    gen = torch.Generator().manual_seed(31415)
    count = max(1, blocks * 2 + 1)
    capacity = math.ceil(16 * count / 128) * 128
    pos = 16 * (count - 1) + local_valid - 1
    q = torch.randn(rows, 128, 256, generator=gen).to(F8)
    kv = torch.randn(capacity, 256, generator=gen)
    kv[pos + 1:] = float("nan")
    kv = kv.to(F8)
    ids = torch.full((rows, 2048), 2**29, dtype=torch.int32)
    for row in range(rows):
        if blocks:
            history = torch.randperm(count - 1, generator=gen)[:blocks - 1]
            selected = torch.cat((history, torch.tensor([count - 1])))
            ids[row, :16 * blocks] = (16 * selected[:, None] + torch.arange(16)).flatten()
    meta = lambda value, size: torch.full((size,), value, dtype=torch.int32)
    addr = torch.tensor([0, capacity], dtype=torch.int32)
    storage = kv.view(-1, 1, 256)
    if paged:
        pages = kv.view(-1, 128, 256)
        addr = torch.arange(len(pages) - 1, -1, -1, dtype=torch.int32)[None]
        storage = pages.view(torch.uint8).flip(0).view(F8)
    args = [q, storage, ids, meta(blocks, rows), meta(0, rows), meta(pos, rows), meta(pos + 1, 1), addr]
    return args, kv


def reference(args, logical_kv, scale):
    q, _, indices, lengths, _, positions, _, _ = args
    output = torch.zeros(len(q), 128, 192)
    lse = torch.full((len(q), 128), -float("inf"))
    for row in range(len(q)):
        length = int(lengths[row])
        steps = list(range((length + 7) // 8))
        if steps and (length % 8 or int(positions[row]) % 16 != 15):
            steps = steps[-1:] + steps[:-1]
        m = None
        denominator = torch.zeros(128)
        numerator = torch.zeros(128, 192)
        alpha = scale * math.log2(math.e)
        for step in steps:
            ids = indices[row, step * 128:min((step + 1) * 128, length * 16)].long()
            ids = ids[(ids >= 0) & (ids <= positions[row])]
            k = logical_kv.float()[ids]
            raw = q[row].float() @ k.T
            high = raw.amax(1)
            next_m = high if m is None else torch.where(high > m + 4.6 / alpha, high, m)
            rho = 0 if m is None else torch.exp2((m - next_m) * alpha)
            p = torch.exp2((raw - next_m[:, None]) * alpha + 4)
            denominator = denominator * rho + p.sum(1)
            numerator = numerator * (rho if m is None else rho[:, None]) + p.to(F8).float() @ k[:, 64:]
            m = next_m
        if m is not None:
            output[row] = numerator / denominator[:, None]
            lse[row] = m * scale + denominator.log() - 4 * math.log(2)
    return output.bfloat16(), lse
