"""gfx938 Q8K8 Stage1 benchmark with the MSA128 FP8 prefill and short-Q cases."""

import argparse
import csv
import itertools
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

from suite_entry import use_local_msa


PAGE, BLOCK, DIM, HEADS, CENTERS = 128, 16, 128, 16, 4
INIT_BLOCKS, LOCAL_BLOCKS = 1, 9

# Request lengths from test_msa128_stage1_prefill_fp8_acc_bench.py.
# Packed MSA128 inputs become contiguous paged inputs for MSA2.
PREFILL_SHAPES = (
    (1, 1024, 16384), (1, 8192, 16384), (1, 16384, 16384), (1, 4096, 54240),
    (1, 2048, 16384), (1, 1024, 147456), (2, 1024, 147456), (4, 1024, 147456),
    (8, 1024, 147456),
)

# Visible lengths used by test_msa128_stage1_decode_bf16.py's FP8 sweep.
DECODE_LENGTHS = (4096, 16384, 65536, 131072, 147456, 148480)


@dataclass(frozen=True)
class Case:
    name: str
    phase: str
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    layout: str

    @property
    def past_lens(self):
        return tuple(k - q for q, k in zip(self.q_lens, self.kv_lens))

    @property
    def label(self):
        return f"{self.name}-{self.layout}"


def uniform(phase, batch, q, kv, layout):
    return Case(f"{phase}-b{batch}-q{q}-kv{kv}", phase, (q,) * batch, (kv,) * batch, layout)


def cases_for(suite):
    prefill = [uniform("prefill", *shape, "contiguous") for shape in PREFILL_SHAPES]
    decode = uniform("decode", 1, 1, 4096, "random")
    ragged = Case("verify-ragged", "verify", (8, 8), (129, 257), "random")
    verify = [uniform("verify", b, 8, 147456 + 8, layout)
              for b, layout in itertools.product((4, 8), ("random", "shared"))]
    if suite == "quick":
        return [prefill[0], prefill[7], decode, ragged, *verify[-2:]]
    if suite == "framework":
        prefill += [uniform("prefill", 4, 1024, 147456, layout)
                    for layout in ("random", "shared")]
        long_decode = [uniform("decode", b, 1, 147456 + 1, layout)
                       for b, layout in itertools.product((4, 8), ("random", "shared"))]
        return [*prefill, decode, *long_decode, ragged, *verify]
    sweep = [uniform("decode" if q == 1 else "verify", b, q, kv, layout)
             for b, q, kv, layout in itertools.product(
                 (4, 8), (1, 8), DECODE_LENGTHS, ("random", "shared"))]
    return [*prefill, decode, ragged, *verify, *sweep]


def ceil_div(number, divisor):
    return (number + divisor - 1) // divisor


def page_layout(case, prefix_tokens, seed):
    """Dense logical page rows, with shared pages restricted to cached history."""
    prefix = min(min(case.past_lens), prefix_tokens) // PAGE
    shared = prefix if case.layout == "shared" else 0
    counts = [ceil_div(n, PAGE) for n in case.kv_lens]
    width = max(counts)
    next_page = shared
    rows = []
    for count in counts:
        private = count - shared
        rows.append([*range(shared), *range(next_page, next_page + private)])
        next_page += private
    permutation = list(range(next_page))
    if case.layout != "contiguous":
        random.Random(seed).shuffle(permutation)
    table = [[permutation[p] for p in row] + [-1] * (width - len(row)) for row in rows]
    return table, next_page, prefix * PAGE, shared * PAGE


def scales_per_page(scale_dim):
    return (PAGE // BLOCK) * CENTERS * DIM // scale_dim


def add_scale_option(parser):
    parser.add_argument("--scale-dim", type=int, choices=(128, 512), default=128,
                        help="FP8 index K elements per FP32 scale (default 128)")


def workload(case, pool_pages, prefix, scale_dim=128):
    total_q = sum(case.q_lens)
    max_kv = max(case.kv_lens)
    stride = ceil_div(ceil_div(max_kv, BLOCK), 32) * 32
    completed = sum(k // BLOCK - p // BLOCK for p, k in zip(case.past_lens, case.kv_lens))
    rankable = sum(
        max(0, pos // BLOCK + 1 - INIT_BLOCKS - LOCAL_BLOCKS)
        for p, k in zip(case.past_lens, case.kv_lens) for pos in range(p, k)
    )
    return {
        "case": case.label,
        "phase": case.phase,
        "layout": case.layout,
        "batch": len(case.q_lens),
        "q_lens": ",".join(map(str, case.q_lens)),
        "kv_lens": ",".join(map(str, case.kv_lens)),
        "total_q": total_q,
        "max_kv_len": max_kv,
        "completed_blocks": completed,
        "rankable_blocks": rankable,
        "useful_qk_flops": rankable * 2 * HEADS * CENTERS * DIM,
        "physical_pages": pool_pages,
        "shared_prefix_tokens": prefix,
        "scale_dim": scale_dim,
        "cache_bytes": pool_pages * ((PAGE // BLOCK) * CENTERS * DIM + 4 * scales_per_page(scale_dim)),
        "score_bytes": total_q * stride * 4,
    }


def prepare(case, args, torch, msa, device):
    table, pool_pages, prefix, shared = page_layout(case, args.shared_prefix, args.seed)
    info = workload(case, pool_pages, shared, args.scale_dim)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    batch = len(case.q_lens)
    bf16 = torch.bfloat16
    fp8 = torch.float8_e4m3fn

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    def offsets(lengths):
        return ints(list(itertools.accumulate(lengths, initial=0)))

    def rand_k(count):
        return torch.randn((count, DIM), dtype=bf16, device=device, generator=generator)

    pages = ints(table)
    cache = torch.empty((pool_pages, PAGE // BLOCK * CENTERS, DIM), dtype=fp8, device=device)
    scales = torch.empty((pool_pages, scales_per_page(args.scale_dim)), dtype=torch.float32, device=device)
    tail = torch.empty((batch, BLOCK, DIM), dtype=bf16, device=device)
    probe = rand_k(1)[0]

    if prefix:
        # Match logical histories across layouts. Only shared mode initializes
        # the common pages once; suffix writes are private in every layout.
        owners = 1 if shared else batch
        prefix_k = rand_k(prefix).repeat(owners, 1)
        msa.msa2_stage1_compress_fp8(
            prefix_k, probe, offsets((prefix,) * owners), ints((0,) * owners),
            pages[:owners], tail[:owners], cache, scales, max_new_tokens=prefix,
        )
        del prefix_k
    suffix_lens = tuple(n - prefix for n in case.past_lens)
    if any(suffix_lens):
        tail = msa.msa2_stage1_compress_fp8(
            rand_k(sum(suffix_lens)), probe, offsets(suffix_lens), ints((prefix,) * batch),
            pages, tail, cache, scales, max_new_tokens=max(suffix_lens),
        )

    fresh = rand_k(info["total_q"])
    q = torch.randn((info["total_q"], HEADS, DIM), dtype=bf16, device=device,
                    generator=generator).to(fp8)
    cu = offsets(case.q_lens)
    past = ints(case.past_lens)
    lengths = ints(case.kv_lens)

    def compress():
        return msa.msa2_stage1_compress_fp8(
            fresh, probe, cu, past, pages, tail, cache, scales, max_new_tokens=max(case.q_lens),
        )

    def score():
        return msa.msa2_stage1_block_max_fp8(
            q, cache, scales, cu, lengths, pages, max_kv_len=info["max_kv_len"],
            init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS, is_prefill=case.phase == "prefill",
        )

    # Populate this step's newly completed centers before timing Score alone.
    compress()
    return info, {"compress": compress, "score": score, "combined": lambda: (compress(), score())}


def measure(call, args, cuda, flush):
    graph_output = None
    if args.mode == "graph":
        stream = cuda.Stream()
        stream.wait_stream(cuda.current_stream())
        with cuda.stream(stream):
            call()
        cuda.current_stream().wait_stream(stream)
        graph = cuda.CUDAGraph()
        with cuda.graph(graph, stream=stream):
            graph_output = call()
        run = graph.replay
    else:
        run = call
    for _ in range(args.warmup):
        run()
    cuda.synchronize()
    start = cuda.Event(enable_timing=True)
    end = cuda.Event(enable_timing=True)
    # Initialize both event objects before collecting samples.
    start.record()
    end.record()
    end.synchronize()
    samples = []
    for _ in range(args.samples):
        if flush is not None:
            flush.zero_()
        start.record()
        for _ in range(args.inner):
            run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / args.inner)
    # Keep capture outputs alive across the timed replays.
    del graph_output
    result = sorted(samples)
    index = (len(result) - 1) * 0.9
    lo, hi = math.floor(index), math.ceil(index)
    p90 = result[lo] + (result[hi] - result[lo]) * (index - lo)
    return {"p50_us": statistics.median(result), "p90_us": p90, "min_us": result[0]}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_scale_option(parser)
    parser.add_argument("--suite", choices=("quick", "framework", "sweep"), default="framework")
    parser.add_argument("--phase", choices=("all", "prefill", "decode", "verify"), default="all")
    parser.add_argument("--case", action="append", help="run labels containing any supplied substring")
    parser.add_argument("--mode", choices=("graph", "eager"), default="graph")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--inner", type=int, default=1, help="launches per event sample")
    parser.add_argument("--flush-mib", type=int, default=0, help="zero this scratch size before each sample")
    parser.add_argument("--shared-prefix", type=int, default=131072, help="maximum shared prefix in tokens")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--csv", type=Path, help="write one CSV row per case and measured operation")
    parser.add_argument("--dry-run", action="store_true", help="print case inventory without importing torch")
    args = parser.parse_args(argv)
    if min(args.warmup, args.device, args.flush_mib, args.shared_prefix) < 0:
        parser.error("warmup, device, flush size, and shared prefix must be nonnegative")
    if min(args.samples, args.inner) < 1:
        parser.error("samples and inner must be positive")
    if args.flush_mib and args.inner != 1:
        parser.error("use --inner=1 when flushing before each call")
    cases = [
        c for c in cases_for(args.suite)
        if (args.phase == "all" or args.phase == c.phase)
        and (not args.case or any(s in c.label for s in args.case))
    ]
    if not cases:
        parser.error("no cases match")
    return args, cases


def main(argv=None):
    args, cases = parse_args(argv)
    if args.dry_run:
        for case in cases:
            _, n_pages, _, shared = page_layout(case, args.shared_prefix, args.seed)
            info = workload(case, n_pages, shared, args.scale_dim)
            print(f"{case.label:<45} Q={case.q_lens} KV={case.kv_lens} "
                  f"complete={info['completed_blocks']} shared={shared} D{args.scale_dim}")
        print(f"{len(cases)} cases")
        return 0

    use_local_msa()
    import torch
    import msa

    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise SystemExit("Select an available gfx938 GPU with --device")
    device = torch.device("cuda", args.device)
    properties = torch.cuda.get_device_properties(device)
    arch = getattr(properties, "gcnArchName", "")
    if arch.split(":")[0] != "gfx938":
        raise SystemExit(f"MSA2 Stage1 Q8K8 requires gfx938, found {arch}")
    torch.cuda.set_device(device)
    print(f"{device} {arch} {properties.name} | torch={torch.__version__} HIP={torch.version.hip}")
    print(f"extension={msa.cuda.__file__}")
    print(f"{args.mode}, D{args.scale_dim}, warmup={args.warmup}, samples={args.samples}x{args.inner}, "
          f"flush={args.flush_mib} MiB | latency in us")
    print(f"{'case':<45} {'blocks':>8} {'compress':>11} {'score':>11} {'combined':>11} {'QK TF/s':>9}")
    flush = (torch.empty(args.flush_mib * 1024**2, dtype=torch.int8, device=device)
             if args.flush_mib else None)
    rows = []
    for case in cases:
        info, operations = prepare(case, args, torch, msa, device)
        timings = {name: measure(call, args, torch.cuda, flush) for name, call in operations.items()}
        score_us = timings["score"]["p50_us"]
        useful_tf_s = info["useful_qk_flops"] / score_us / 1e6 if score_us > 0 else 0.0
        print(f"{case.label:<45} {info['completed_blocks']:8} "
              f"{timings['compress']['p50_us']:11.3f} {score_us:11.3f} "
              f"{timings['combined']['p50_us']:11.3f} {useful_tf_s:9.3f}", flush=True)
        for name, timing in timings.items():
            rows.append({
                **info, "operation": name, "mode": args.mode, "device": str(device), "arch": arch,
                "torch": torch.__version__, "hip": torch.version.hip, "extension": msa.cuda.__file__,
                "seed": args.seed, "warmup": args.warmup, "samples": args.samples, "inner": args.inner,
                "flush_mib": args.flush_mib, "useful_qk_tf_s": useful_tf_s if name == "score" else "",
                **timing,
            })
        del operations
    if args.csv:
        with args.csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
