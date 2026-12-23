"""Standalone gfx938 benchmark for Q8KV8 Stage3 and its split combine."""

import argparse
import csv
from pathlib import Path
import statistics

import torch

from suite_entry import use_local_msa


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prefill", "decode", "both"), default="both")
    parser.add_argument("--layout", choices=("paged", "flat"), default="paged")
    parser.add_argument("--indices", choices=("spread", "stage2"), default="spread",
                        help="spread blocks uniformly or run Stage1 and Stage2 once before timing Stage3")
    parser.add_argument("--scale-dim", type=int, choices=(128, 512), default=512,
                        help="Stage1 index K scale granularity for --indices stage2 (default 512)")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--prefill-q", type=int, default=32, help="prefill queries per request")
    parser.add_argument("--decode-q", type=int, default=1, help="decode/verify queries per request")
    parser.add_argument("--kv-tokens", type=int, default=8192, help="total KV tokens per request")
    parser.add_argument("--splits", type=int, nargs="+", choices=(0, 1, 2, 4, 8, 16), default=[0, 1, 2, 4, 8],
                        help="decode/verify KV split counts, 0 selects automatically (prefill always uses 1)")
    parser.add_argument("--device", type=int, default=0, help="visible device ordinal")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls-per-replay", type=int, default=8)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.prefill_q, args.decode_q, args.samples, args.calls_per_replay) < 1 or args.warmup < 0:
        parser.error("batch, query lengths, samples and calls per replay must be positive; warmup must be nonnegative")
    active_q = [q for phase, q in (("prefill", args.prefill_q), ("decode", args.decode_q))
                if args.phase in (phase, "both")]
    if args.kv_tokens < max(active_q) or args.kv_tokens > 1048576:
        parser.error("KV length must cover the active query lengths and be at most 1048576")
    return args


def stage2_indices(phase, batch, q_len, kv_len, device, scale_dim=512):
    """Compute logical block IDs using the same synthetic index inputs as the Stage1 benchmark."""
    import msa
    from benchmark_msa2_stage1_fp8 import prepare, uniform

    case = uniform(phase, batch, q_len, kv_len, "random")
    options = argparse.Namespace(seed=2026, shared_prefix=0, scale_dim=scale_dim)
    _, calls = prepare(case, options, torch, msa, device)
    return msa.msa2_stage2_topk_select(*calls["score"]())


def make_case(batch, q_len, kv_len, layout, device, *, indices="spread", phase="prefill", scale_dim=512):
    rows = batch * q_len
    position = torch.arange(kv_len - q_len, kv_len, dtype=torch.int32, device=device).repeat(batch)
    visible = position // 16 + 1
    if indices == "stage2":
        ids, lengths = stage2_indices(phase, batch, q_len, kv_len, device, scale_dim)
        if not torch.equal(lengths, visible.clamp_max(128)):
            raise RuntimeError("unexpected Stage2 selection lengths")
        frontier = ids.gather(1, (lengths.long() - 1)[:, None]).squeeze(1)
        if not torch.equal(frontier, visible - 1):
            raise RuntimeError("expected the current block at the end of every Stage2 selection")
    else:
        lengths = visible.clamp_max(128)
        slot = torch.arange(128, dtype=torch.int32, device=device)
        # Spread history across visible pages while keeping the frontier last.
        scattered = slot * (visible[:, None] - 1) // 127
        ids = torch.where(visible[:, None] > 128, scattered, slot)
        ids.masked_fill_(slot >= lengths[:, None], -1)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device) * q_len
    seq = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    generator = torch.Generator(device=device).manual_seed(938)
    fp8 = torch.float8_e4m3fn
    q = torch.randn((rows, 128, 256), device=device, generator=generator).to(fp8)
    if layout == "paged":
        width = (kv_len + 127) // 128
        page_table = torch.randperm(batch * width, generator=generator, device=device).int().view(batch, width)
        kv = torch.randn((batch * width, 128, 256), device=device, generator=generator).to(fp8)
        address = dict(page_table=page_table)
    else:
        kv = torch.randn((batch * kv_len, 1, 256), device=device, generator=generator).to(fp8)
        address = dict(kv_indptr=torch.arange(batch + 1, dtype=torch.int32, device=device) * kv_len)
    qk_scale = torch.ones((), dtype=torch.float32, device=device)
    p_scale = torch.full((), 128.0, dtype=torch.float32, device=device)
    active = (16 * lengths - (15 - position % 16)).sum().item()
    return (q, kv, ids, lengths, cu_q, seq, qk_scale, qk_scale, qk_scale), address, p_scale, active


def measure(fn, warmup, samples, calls_per_replay):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(max(1, warmup)):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls_per_replay):
            fn()
    graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / calls_per_replay)
    return statistics.median(times), sorted(times)[(samples * 9 - 1) // 10]


def benchmark(args, device):
    from msa import msa2_stage3_attention_fp8, msa2_stage3_combine_fp8, msa2_stage3_num_splits

    phases = ("prefill", "decode") if args.phase == "both" else (args.phase,)
    records = []
    for phase in phases:
        q_len = args.prefill_q if phase == "prefill" else args.decode_q
        inputs, address, p_scale, active = make_case(
            args.batch, q_len, args.kv_tokens, args.layout, device, indices=args.indices, phase=phase,
            scale_dim=args.scale_dim,
        )
        rows = args.batch * q_len
        kv_capacity = (
            address["page_table"].size(1) * 128 if "page_table" in address else inputs[1].size(0) // args.batch
        )
        output = torch.empty((rows, 128, 192), device=device, dtype=torch.bfloat16)
        lse = torch.empty((rows, 128), device=device)
        for requested in ([1] if phase == "prefill" else args.splits):
            # Size the workspace on the host, but let the timed call exercise auto dispatch.
            splits = requested or msa2_stage3_num_splits(rows, args.batch, kv_capacity)
            kwargs = dict(
                **address, p_scale=p_scale, num_splits=requested, out=output, out_lse=lse, return_lse=True,
            )
            if splits > 1:
                partial_o = torch.empty((rows, splits, 128, 192), device=device)
                partial_lse = torch.empty((rows, splits, 128), device=device)
                kwargs.update(partial_o=partial_o, partial_lse=partial_lse)

            def run():
                msa2_stage3_attention_fp8(*inputs, **kwargs)

            p50, p90 = measure(run, args.warmup, args.samples, args.calls_per_replay)
            combine_p50 = None
            if splits > 1:
                def combine():
                    msa2_stage3_combine_fp8(partial_o, partial_lse, return_lse=True, out=output, out_lse=lse)

                combine_p50, _ = measure(combine, args.warmup, args.samples, args.calls_per_replay)
            useful_tflops = 2 * active * 128 * (256 + 192) / (p50 * 1e6)
            record = dict(
                phase=phase, layout=args.layout, batch=args.batch, q_len=q_len, rows=rows,
                kv_tokens=args.kv_tokens, splits=splits, attended_tokens=active, p50_us=p50,
                p90_us=p90, combine_p50_us=combine_p50, useful_tflops=useful_tflops,
                warmup=args.warmup, samples=args.samples, calls_per_replay=args.calls_per_replay,
                indices=args.indices, scale_dim=args.scale_dim if args.indices == "stage2" else None,
                requested_splits=requested,
            )
            records.append(record)
            print(
                f"{phase:7s} {args.layout:5s} R={rows:<5d} KV={args.kv_tokens:<8d} "
                f"requested={requested} S={splits} "
                f"p50={p50:9.2f} us  p90={p90:9.2f} us  useful={useful_tflops:.2f} TF/s"
                + (f"  combine-only={combine_p50:.2f} us" if combine_p50 is not None else ""),
                flush=True,
            )
    return records


def main():
    args = parse_args()
    if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
        raise SystemExit("select an available gfx938 device")
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "unknown")
    if arch.split(":")[0] != "gfx938":
        raise SystemExit(f"Stage3 benchmark requires gfx938, got {arch}")
    use_local_msa()
    from msa import cuda

    scale = f" D{args.scale_dim}" if args.indices == "stage2" else ""
    print(f"{props.name} {arch} HIP {torch.version.hip}  {cuda.__file__}  "
          f"indices={args.indices}{scale}", flush=True)
    with torch.cuda.device(device):
        records = benchmark(args, device)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
