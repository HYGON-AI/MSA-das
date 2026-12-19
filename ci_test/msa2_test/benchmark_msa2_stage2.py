"""Benchmark gfx938 Exact Top128 with preallocated outputs and GPU events."""

import argparse
import csv
from pathlib import Path

import torch

from benchmark_msa2_stage1_fp8 import (
    BLOCK, INIT_BLOCKS, LOCAL_BLOCKS, add_scale_option, ceil_div, prepare, uniform,
)
from benchmark_msa2_stage3_fp8 import measure
from suite_entry import use_local_msa


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--q-len", type=int, default=1, help="queries per request")
    parser.add_argument("--kv-tokens", type=int, default=16384, help="total KV tokens per request")
    parser.add_argument("--source", choices=("stage1", "random", "ascending", "equal", "ties"),
                        default="stage1", help="use actual Stage1 scores or synthetic FP32 values")
    add_scale_option(parser)
    parser.add_argument("--include-score", action="store_true",
                        help="also time Stage1 score followed by Top128 (requires --source stage1)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls-per-replay", type=int, default=20)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.q_len, args.samples, args.calls_per_replay) < 1 or args.warmup < 0:
        parser.error("batch, q-len, samples and calls per replay must be positive and warmup nonnegative")
    if not args.q_len <= args.kv_tokens <= 1048576:
        parser.error("kv-tokens must cover the query and be at most 1048576")
    if args.include_score and args.source != "stage1":
        parser.error("--include-score requires --source stage1")
    return args


def make_scores(args, device):
    if args.source == "stage1":
        import msa

        case = uniform(args.phase, args.batch, args.q_len, args.kv_tokens, "random")
        options = argparse.Namespace(seed=args.seed, shared_prefix=0, scale_dim=args.scale_dim)
        _, calls = prepare(case, options, torch, msa, device)
        return calls["score"](), calls["score"]

    # Match Stage1's column padding and causal visibility for each query.
    width = ceil_div(ceil_div(args.kv_tokens, BLOCK), 32) * 32
    positions = torch.arange(args.kv_tokens - args.q_len, args.kv_tokens, dtype=torch.int32, device=device)
    visible = (positions // BLOCK + 1).repeat(args.batch)
    shape = (len(visible), width)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    if args.source == "random":
        score = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    elif args.source == "ties":
        score = torch.randint(-10, 11, shape, generator=generator, device=device, dtype=torch.int32).float()
    elif args.source == "ascending":
        score = torch.arange(width, device=device, dtype=torch.float32).repeat(shape[0], 1)
    else:
        score = torch.zeros(shape, device=device, dtype=torch.float32)
    return (score, visible), None


def benchmark(args, device):
    from msa import msa2_stage2_topk_select

    (score, visible), run_score = make_scores(args, device)
    rows, width = score.shape
    ids = torch.empty((rows, 128), device=device, dtype=torch.int32)
    lengths = torch.empty_like(visible)

    def select(scores, counts):
        return msa2_stage2_topk_select(scores, counts, INIT_BLOCKS, LOCAL_BLOCKS, ids, lengths)

    def topk():
        return select(score, visible)

    topk()
    if not torch.equal(lengths, visible.clamp_max(128)):
        raise RuntimeError("unexpected Top128 output lengths")
    cases = [("topk", topk)]
    if args.include_score:
        cases.append(("score+topk", lambda: select(*run_score())))
    records = []
    for op, fn in cases:
        p50, p90 = measure(fn, args.warmup, args.samples, args.calls_per_replay)
        records.append(dict(
            op=op, phase=args.phase, source=args.source, batch=args.batch, q_len=args.q_len,
            kv_tokens=args.kv_tokens, rows=rows, score_stride=width, seed=args.seed,
            scale_dim=args.scale_dim if run_score else None, p50_us=p50, p90_us=p90,
            warmup=args.warmup, samples=args.samples, calls_per_replay=args.calls_per_replay,
        ))
        print(f"{op:10s} {args.phase} B={args.batch} Q={args.q_len} KV={args.kv_tokens} "
              f"R={rows} S={width} p50={p50:.2f} us  p90={p90:.2f} us", flush=True)
    return records


def main():
    args = parse_args()
    if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
        raise SystemExit("select an available gfx938 device")
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        raise SystemExit(f"Stage2 benchmark requires gfx938, got {props.gcnArchName}")
    use_local_msa()
    from msa import cuda

    source = f"stage1 D{args.scale_dim}" if args.source == "stage1" else args.source
    print(f"{props.name} {props.gcnArchName} HIP {torch.version.hip}  {cuda.__file__}  source={source}",
          flush=True)
    with torch.cuda.device(device):
        records = benchmark(args, device)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
