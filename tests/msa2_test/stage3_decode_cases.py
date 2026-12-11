"""Shared input generation and independent CPU reference for gfx946 decode."""
import math
import os

import torch


def load_ops():
    if os.getenv("MSA2_STAGE3_LIB"):
        torch.ops.load_library(os.environ["MSA2_STAGE3_LIB"])
    else:
        import msa._msa2  # noqa: F401


def inputs(lengths, paged=False):
    rng = torch.Generator().manual_seed(123)
    rows = len(lengths)
    # Two queries per request exercise distinct causal frontiers.
    request = torch.arange(rows, dtype=torch.int32) // 2
    batch = (rows + 1) // 2
    stride = 2176
    seq = torch.full((batch,), stride, dtype=torch.int32)
    position = torch.tensor([stride - (2 - i % 2) for i in range(rows)], dtype=torch.int32)
    q = torch.randint(-2, 3, (rows, 128, 256), generator=rng).to(torch.float8_e4m3fn)
    logical = torch.randint(-3, 4, (batch, stride, 256), generator=rng).to(torch.float8_e4m3fn)
    tokens = torch.full((rows, 2048), 2147483647, dtype=torch.int32)
    for i, length in enumerate(lengths):
        if length:
            local = int(position[i]) // 16
            chosen = torch.randperm(local, generator=rng)[:length - 1].tolist() + [local]
            tokens[i, :length * 16] = (16 * torch.tensor(chosen)[:, None] + torch.arange(16)).flatten()
    if paged:
        n = batch * (stride // 128)
        table = torch.arange(n - 1, -1, -1, dtype=torch.int32).reshape(batch, -1)
        storage = torch.empty((n, 132, 256), dtype=torch.float8_e4m3fn)
        kv = storage[:, :128]
        kv.view(torch.uint8)[table.flatten().long()] = logical.reshape(n, 128, 256).view(torch.uint8)
        # Copy full storage to preserve page padding when staging to device.
        dev_kv = storage.cuda()[:, :128]
    else:
        table = torch.arange(batch + 1, dtype=torch.int32) * stride
        dev_kv = logical.reshape(-1, 1, 256).cuda()
    device_args = (q.cuda(), dev_kv, tokens.cuda(), torch.tensor(lengths, dtype=torch.int32, device="cuda"),
                   request.cuda(), position.cuda(), seq.cuda(), table.cuda())
    return device_args, (q.float(), logical.float(), tokens, request, position, lengths)


def reference(case, splits, scale):
    q, kv, tokens, request, position, lengths = case
    outs = torch.zeros((len(lengths), 128, 192))
    lses = torch.full((len(lengths), 128), -torch.inf)
    alpha = scale * math.log2(math.e)
    for row, length in enumerate(lengths):
        if not length:
            continue
        count = (length + 7) // 8
        order = list(range(count))
        if length % 8 or (int(position[row]) + 1) % 16:
            order = order[-1:] + order[:-1]
        part_o, part_lse = [], []
        for s in range(splits):
            group = order[count * s // splits:count * (s + 1) // splits]
            if not group:
                continue
            m = None
            total = torch.zeros((128, 1))
            accum = torch.zeros((128, 192))
            for tile in group:
                ids = tokens[row, tile * 128:min((tile + 1) * 128, length * 16)].long()
                ids = ids[(ids >= 0) & (ids <= position[row])]
                keys = kv[request[row], ids]
                raw = q[row] @ keys.T
                maximum = raw.amax(1, keepdim=True)
                ref = maximum if m is None else torch.where(maximum > m + 4.6 / alpha, maximum, m)
                if m is not None:
                    factor = torch.exp2((m - ref) * alpha)
                    accum *= factor
                    total *= factor
                p = torch.exp2(torch.addcmul(4.0 - ref * alpha, raw, torch.tensor(alpha)))
                total += p.sum(1, keepdim=True)
                accum += p.to(torch.float8_e4m3fn).float() @ keys[:, 64:]
                m = ref
            part_o.append(accum / total)
            part_lse.append(m * scale + total.log() - 4 * math.log(2))
        logs = torch.stack(part_lse)
        outs[row] = (torch.stack(part_o) * logs.softmax(0)).sum(0)
        lses[row] = torch.logsumexp(logs, 0).squeeze(-1)
    return outs.bfloat16(), lses
