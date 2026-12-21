"""Time MSA v1 Top16 on gfx938. Only Stage2 runs inside the timed graph."""

import argparse
import csv
from pathlib import Path
import statistics
from typing import NamedTuple

import torch

import msa


class Case(NamedTuple):
    phase: str = "decode"
    batch: int = 4
    q_len: int = 1
    kv_tokens: int = 16384
    capacity: int = 0  # Zero uses the Stage1 padding rule.


QUICK = [
    Case("prefill", 1, 1024, 16384),
    Case("decode", 4, 1, 16384),
    Case("verify", 8, 8, 147456),
]
TYPICAL = QUICK + [
    Case("prefill", 4, 2048, 4096),
    Case("prefill", 1, 4096, 147456),
    Case("decode", 1, 1, 4096),
    Case("decode", 8, 1, 147456),
    Case("decode", 16, 1, 16384),
    Case("decode", 32, 1, 147456),
    Case("verify", 1, 8, 4096),
    Case("verify", 4, 8, 16384),
    Case("verify", 16, 8, 147456),
    Case("verify", 32, 8, 147456),
]
BOUNDARY = [
    Case("decode", 1, 1, 16384, 8193),
    Case("decode", 8, 1, 147456, 8192),
    Case("verify", 4, 8, 16384, 8193),
    Case("prefill", 1, 128, 16384, 1152),
    Case("prefill", 1, 129, 16384, 1152),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("quick", "typical", "boundary", "all", "custom"),
                        help="default is typical, or custom with shape arguments. "
                             "The all suite combines typical and boundary.")
    custom = parser.add_argument_group("single case (default decode, B=4, q=1, KV=16384)")
    custom.add_argument("--phase", choices=("prefill", "decode", "verify"))
    custom.add_argument("--batch", type=int)
    custom.add_argument("--q-len", type=int, help="queries per request")
    custom.add_argument("--kv-tokens", type=int, help="total KV tokens per request")
    custom.add_argument("--capacity", type=int, help="score columns K (0 uses Stage1 padding)")
    parser.add_argument("--source", choices=("stage1", "stage1-fp8", "random", "ties", "equal"),
                        default="stage1", help="stage1 uses BF16, synthetic scores use the causal mask")
    parser.add_argument("--k-end", choices=("auto", "on", "off", "both"), default="auto",
                        help="auto passes k_end for decode and verify")
    parser.add_argument("--output", choices=("alloc", "prealloc", "both"), default="alloc")
    parser.add_argument("--force-begin", type=int, default=0)
    parser.add_argument("--force-end", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls-per-replay", type=int, default=20)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    shape = {key: vars(args)[key] for key in Case._fields if vars(args)[key] is not None}
    if shape and args.suite not in (None, "custom"):
        parser.error("shape arguments require --suite custom")
    case = Case(**shape)
    if min(case.batch, case.q_len, args.samples, args.calls_per_replay) < 1 or args.warmup < 0:
        parser.error("batch, q-len, samples and calls per replay must be positive and warmup nonnegative")
    if case.q_len > case.kv_tokens or case.capacity < 0:
        parser.error("kv-tokens must cover q-len and capacity must be nonnegative")
    if min(args.force_begin, args.force_end) < 0 or args.force_begin + args.force_end > 16:
        parser.error("forced block counts must be nonnegative and sum to at most 16")
    suites = dict(quick=QUICK, typical=TYPICAL, boundary=BOUNDARY, all=TYPICAL + BOUNDARY, custom=[case])
    return args, suites[args.suite or ("custom" if shape else "typical")]


def make_scores(case, args):
    phase, batch, q_len, kv, capacity = case
    rows = batch * q_len
    valid = (kv + 127) // 128
    width = capacity or ((valid + 127) // 128 * 128)
    if not valid <= width < 12288:
        raise ValueError(f"expected {valid} <= K < 12288, got {width}")
    ends = torch.arange(kv - q_len + 1, kv + 1, device="cuda", dtype=torch.int32).repeat(batch)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    if args.source.startswith("stage1"):
        q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
        k = torch.randn(batch * kv, 1, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
        scale = None
        if args.source == "stage1-fp8":
            q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
            scale = torch.ones(1, device="cuda")
        scores = msa.msa128_stage1_page_max(
            q, k, torch.full((batch,), q_len, dtype=torch.int32), torch.full((batch,), kv, dtype=torch.int32),
            q_scale=scale, k_scale=scale, is_prefill=phase == "prefill",
            is_decode=phase == "decode", is_verify=phase == "verify",
        )
        if width != scores.size(1):
            # Model a graph's fixed page capacity, including the speculative tail.
            scores = torch.nn.functional.pad(scores, (0, 0, 0, width - scores.size(1)), value=-torch.inf)
    else:
        shape = (4, width, rows)
        if args.source == "random":
            scores = torch.randn(shape, device="cuda", generator=generator)
        elif args.source == "ties":
            scores = torch.randint(-8, 9, shape, device="cuda", generator=generator).float()
        else:
            scores = torch.zeros(shape, device="cuda")
        scores.masked_fill_(torch.arange(width, device="cuda")[:, None] * 128 >= ends, -torch.inf)
    return scores, ends, valid


def measure(fn, args):
    # Eager peak allocation minus retained output, in PyTorch allocator bytes.
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    temporary = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
    del result

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(max(1, args.warmup)):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(args.calls_per_replay):
            fn()
    for _ in range(args.warmup):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(args.samples):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000 / args.calls_per_replay)
    return statistics.median(times), sorted(times)[(args.samples * 9 - 1) // 10], temporary


def benchmark(case, args):
    scores, ends, valid = make_scores(case, args)
    heads, width, rows = scores.shape
    bounds = ("off", "on") if args.k_end == "both" else (args.k_end,)
    outputs = ("alloc", "prealloc") if args.output == "both" else (args.output,)
    for mode in bounds:
        use_end = mode == "on" or (mode == "auto" and case.phase != "prefill")
        for output in outputs:
            buf = None
            if output == "prealloc":
                buf = torch.empty((rows, heads, 16), device="cuda", dtype=torch.int32)

            def run():
                return msa.msa128_stage2_topk_select(
                    scores, num_valid_pages=valid, k_end=ends if use_end else None, output=buf,
                    force_begin_blocks=args.force_begin, force_end_blocks=args.force_end,
                )

            p50, p90, temporary = measure(run, args)
            print(f"{case.phase:7s} B={case.batch:2d} q={case.q_len:4d} KV={case.kv_tokens:6d} "
                  f"Q={rows:4d} K={width:4d} k_end={int(use_end)} {output:8s} "
                  f"p50={p50:.3f} us p90={p90:.3f} us temporary={temporary} B", flush=True)
            yield dict(
                phase=case.phase, batch=case.batch, q_len=case.q_len, kv_tokens=case.kv_tokens,
                total_q=rows, heads=heads, capacity=width, valid_pages=valid, source=args.source,
                k_end=use_end, output=output, force_begin=args.force_begin, force_end=args.force_end,
                seed=args.seed, warmup=args.warmup, samples=args.samples,
                calls_per_replay=args.calls_per_replay, p50_us=p50, p90_us=p90, temporary_bytes=temporary,
            )


def main():
    args, cases = parse_args()
    if not 0 <= args.device < torch.cuda.device_count():
        raise SystemExit("select an available gfx938 device")
    props = torch.cuda.get_device_properties(args.device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        raise SystemExit(f"expected gfx938, got {props}")
    print(f"{props.name} {props.gcnArchName} HIP {torch.version.hip} {msa.cuda.__file__} "
          f"source={args.source} seed={args.seed}", flush=True)
    with torch.cuda.device(args.device):
        records = [record for case in cases for record in benchmark(case, args)]
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
