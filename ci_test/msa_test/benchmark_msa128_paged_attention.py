"""Compare MSA v1 legacy and direct-page paths on gfx938 with GPU graph replay."""

import argparse
import csv
from pathlib import Path
import random
import statistics

import torch

import msa


QUICK = [
    ("prefill", 1, 1024, 16384),
    ("decode", 1, 1, 4096),
    ("verify", 8, 8, 147520),
]
TYPICAL = [
    ("prefill", 1, 512, 512),
    QUICK[0],
    ("prefill", 1, 2048, 147456),
    ("prefill", 2, 2048, 147456),
    ("prefill", 1, 4096, 65536),
    QUICK[1],
    ("decode", 4, 1, 16384),
    ("decode", 8, 1, 147456),
    ("decode", 32, 1, 65536),
    ("verify", 1, 8, 4096),
    ("verify", 4, 8, 16384),
    QUICK[2],
    ("verify", 16, 8, 65536),
]
# Exercise the 1153-page boundary and caches beyond the 2/4 GiB offsets.
# Keep these out of the typical mean and the quick CI run.
EDGE = [
    (phase, batch, q_len, kv_len)
    for phase, q_len in (("decode", 1), ("verify", 8))
    for batch, kv_len in (
        (3, 147584), (8, 151552), (8, 1048576), (8, 524288), (16, 524288),
        (32, 262144), (32, 147520), (64, 147520),
    )
]
SUITES = {"quick": QUICK, "typical": TYPICAL, "edge": EDGE}


def make_paths(phase, batch, q_len, kv_len, dtype, seed):
    prefill = phase == "prefill"
    fp8 = dtype == torch.float8_e4m3fn
    rows = batch * q_len
    pages = (kv_len + 127) // 128
    pool = batch * pages
    generator = torch.Generator(device="cuda").manual_seed(seed)
    ints = dict(device="cuda", dtype=torch.int32)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator).to(dtype)

    table = torch.randperm(pool, generator=generator, **ints).view(batch, pages)
    ends = torch.arange(kv_len - q_len + 1, kv_len + 1, **ints).repeat(batch)
    lens = torch.full((batch,), kv_len, **ints)
    offsets = lens - q_len
    cu = torch.arange(batch + 1, **ints) * q_len if prefill else None
    q_lens = torch.full((batch,), q_len, **ints)
    # Original Prefill plans on the CPU. Short-Q plans use live GPU lengths.
    if prefill:
        q_lens = q_lens.cpu()
    k_lens = lens.cpu() if prefill else lens
    capacity = {} if prefill else {"max_kv_len": kv_len}
    unit = torch.ones(1, device="cuda")
    scale = dict(q_scale=unit, k_scale=unit) if fp8 else {}
    main_scale = dict(**scale, v_scale=unit, p_scale=unit) if fp8 else {}
    iq = rand(batch, q_len, 4, 128)
    ik = rand(pool, 1, 128, 128)
    q = rand(rows, 64, 128)
    k, v = (rand(pool, 128, 4, 128) for _ in range(2))
    if not prefill:
        q = q.view(batch, q_len, 64, 128)
    token_meta = msa.get_mla_metadata()[0]
    page_meta = msa.get_mla_metadata()[0]

    def separate():
        scores = msa.msa128_stage1_page_max(
            iq.flatten(0, 1), ik, q_lens, k_lens, k_end=ends, kv_indices=table.flatten(),
            is_prefill=prefill, is_decode=phase == "decode", is_verify=phase == "verify",
            **scale, **capacity,
        )
        return msa.msa128_stage2_topk_select(scores, num_valid_pages=pages, k_end=ends)

    def select():
        return msa.msa128_select_pages(iq, ik, table, ends, **scale)

    def expanded_attention(ids):
        if not prefill:
            ids = ids.view(batch, q_len, 4, 16)
        tokens = msa.msa128_expand_block_indexes(
            ids, qo_offset=offsets, seqused_k=lens, page_table=table,
            cu_seqlens_q=cu, s_q_axis=0 if prefill else 1,
        )
        if prefill:
            return msa.flash_mla_sparse_fwd(q, k, tokens, 128**-0.5, v=v, **main_scale)
        return msa.flash_mla_with_kvcache(
            q, k, None, None, 128, token_meta, indices=tokens, v_cache=v,
            is_fp8_kvcache=fp8, **main_scale,
        )

    def paged_attention(ids):
        if prefill:
            return msa.flash_mla_sparse_fwd(
                q, k, ids, 128**-0.5, v=v, k_end=ends, page_table=table, cu_seqlens_q=cu,
                **main_scale,
            )
        return msa.flash_mla_with_kvcache(
            q, k, table, None, 128, page_meta, indices=ids, v_cache=v, k_end=ends,
            is_fp8_kvcache=fp8, **main_scale,
        )

    ids = separate()
    torch.testing.assert_close(select(), ids, rtol=0, atol=0)
    baseline = expanded_attention(ids)
    torch.testing.assert_close(paged_attention(ids), baseline, rtol=0, atol=0, equal_nan=True)
    return {
        "separate": separate,
        "select": select,
        "expand_s3": lambda: expanded_attention(ids),
        "paged_s3": lambda: paged_attention(ids),
        "legacy": lambda: expanded_attention(separate()),
        "no_expand": lambda: paged_attention(separate()),
        "joint": lambda: paged_attention(select()),
    }


def measure(paths, calls, samples):
    graphs, outputs = {}, {}
    for name, run in paths.items():
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(calls):
                outputs[name] = run()
        graphs[name] = graph
        for _ in range(4):
            graph.replay()
    for old, new in (("separate", "select"), ("expand_s3", "paged_s3"),
                     ("legacy", "no_expand"), ("legacy", "joint")):
        torch.testing.assert_close(outputs[new], outputs[old], rtol=0, atol=0, equal_nan=True)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rng = random.Random(31)
    order = list(paths)
    timings = {name: [] for name in order}
    for step in range(samples + 2):
        rng.shuffle(order)
        for name in order:
            graph = graphs[name]
            graph.replay()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            if step >= 2:
                timings[name].append(start.elapsed_time(end) * 1000 / calls)
    return {name: statistics.median(times) for name, times in timings.items()}


def run(args):
    print(msa.cuda.__file__, torch.cuda.get_device_properties(0), flush=True)
    cases = SUITES[args.suite]
    dtypes = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}
    for phase, batch, q_len, kv_len in cases:
        for name, dtype in dtypes.items():
            if args.dtype not in (name, "both"):
                continue
            paths = make_paths(phase, batch, q_len, kv_len, dtype, args.seed)
            calls = 2 if q_len >= 1024 else 5 if q_len > 1 or batch * kv_len > 10**6 else 15
            t = measure(paths, calls, args.samples)
            del paths
            row = dict(dtype=name, phase=phase, batch=batch, q_len=q_len, kv_len=kv_len,
                       seed=args.seed, calls=calls, samples=args.samples)
            row.update({f"{k}_us": round(val, 3) for k, val in t.items()})
            for label, old, new in (
                ("selection", "separate", "select"),
                ("attention", "expand_s3", "paged_s3"),
                ("no_expand", "legacy", "no_expand"),
                ("joint", "legacy", "joint"),
            ):
                row[f"{label}_saving_pct"] = round(100 * (1 - t[new] / t[old]), 2)
            print(f"{phase:7} {name:4} B={batch:2} Q={q_len:4} KV={kv_len:6}  "
                  f"legacy={t['legacy']:.2f} no_expand={t['no_expand']:.2f} "
                  f"joint={t['joint']:.2f} us  saved={row['joint_saving_pct']:.2f}%", flush=True)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), default="quick")
    parser.add_argument("--dtype", choices=("both", "bf16", "fp8"), default="both")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--csv", type=Path, default=Path("msa128_paged_attention.csv"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = None
        for row in run(args):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
