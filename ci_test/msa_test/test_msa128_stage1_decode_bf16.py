"""Stage1 BF16 decode benchmark and shared logic for the FP8 entry point."""
from __future__ import annotations

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile


PAGE, HQ, HKV, DIM = 128, 4, 1, 128
torch = None  # Imported only after CLI validation and kernel selection.


def pages(length):
    return (length + PAGE - 1) // PAGE


def score_pages(capacity):
    return ((pages(capacity) + 127) // 128) * 128


def numbers(value):
    try:
        result = tuple(int(x) for x in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result or any(x < 0 for x in result):
        raise argparse.ArgumentTypeError("lengths must be nonnegative")
    return result


@dataclass(frozen=True)
class Case:
    name: str
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    layout: str = "random"
    bounds: str = "explicit"  # explicit k_end, inferred causal, or noncausal


def cases_from_args(args):
    if args.pre_kv_lens is not None:
        if args.kv_lens is not None or args.q_lens is not None:
            raise ValueError("--pre-kv-lens cannot be combined with --kv-lens/--q-lens")
        if args.bounds != "explicit":
            raise ValueError("--pre-kv-lens uses the explicit target-verify k_end contract")
        q = (args.verify_q,) * len(args.pre_kv_lens)
        cases = [Case("framework-custom", q,
                      tuple(x + args.verify_q for x in args.pre_kv_lens), layout)
                 for layout in args.layouts]
        return validate_cases(cases, args)
    if args.suite == "framework" and args.q_lens is None and args.kv_lens is None:
        cases = [Case(f"b{b}-verify{args.verify_q}-pre{length}",
                      (args.verify_q,) * b, (length + args.verify_q,) * b, layout)
                 for b, length, layout in itertools.product(
                     args.batches, args.pre_lengths, args.layouts)]
        return validate_cases(cases, args)
    if (args.q_lens is None) != (args.kv_lens is None):
        raise ValueError("--q-lens and --kv-lens must be supplied together")
    if args.q_lens is not None:
        cases = [Case("custom", args.q_lens, args.kv_lens, x, args.bounds)
                 for x in args.layouts]
    elif args.suite == "quick":
        cases = [
            Case("decode", (1,), (4096,)),
            Case("verify-ragged", (8, 8), (129, 257)),
            Case("verify-long-shared", (8,) * 8, (147464,) * 8, "shared"),
        ]
    elif args.suite == "correctness":
        cases = []
        for b, r in itertools.product((1, 2, 4, 5, 6, 8, 9, 10), (1, 8)):
            for layout in ("contiguous", "random", "shared"):
                cases.append(Case(f"ragged-b{b}-r{r}", (r,) * b,
                                  tuple(129 + 128 * i for i in range(b)), layout))
        for length, r in itertools.product(
                (0, 1, 127, 128, 129, 255, 256, 257, 15*128, 16*128, 17*128), (1, 8)):
            cases.append(Case(f"boundary-{length}-r{r}", (r,), (length,)))
        cases += [
            Case("mixed-r1-r8", (1, 8, 1, 8), (129, 257, 0, 2049)),
            Case("empty-query-segment", (0, 8, 0, 1), (129, 257, 0, 1)),
            Case("zero-total-q", (0, 0), (129, 0)),
            Case("inferred-causal", (1, 8), (129, 257), bounds="inferred"),
            Case("noncausal", (1, 8), (129, 257), bounds="noncausal"),
        ]
    else:
        cases = [Case(f"b{b}-r{r}-l{length}", (r,) * b, (length,) * b, layout)
                 for b, r, length, layout in itertools.product(
                     args.batches, args.queries, args.lengths, args.layouts)]
    if args.suite == "correctness" and args.q_lens is None and args.metadata_mode == "cpu-capacity":
        cases = [c for c in cases if c.bounds == "explicit"]
    return validate_cases(cases, args)


def validate_cases(cases, args):
    for case in cases:
        if not case.q_lens or len(case.q_lens) != len(case.kv_lens):
            raise ValueError("query and KV length lists must have the same positive size")
        if args.metadata_mode == "cpu-capacity" and case.bounds != "explicit":
            # Fixed CPU lengths cannot infer the changing live causal offset.
            raise ValueError("cpu-capacity requires explicit k_end; use gpu-live for inferred/noncausal cases")
        if max(case.kv_lens) > args.capacity:
            raise ValueError(f"{case.name}: live KV exceeds --capacity")
    return cases


def visible_ends(q_lens, kv_lens, bounds):
    result = []
    for q, length in zip(q_lens, kv_lens):
        # Explicit verify has right-aligned continuous positions. Short synthetic
        # boundary cases may have leading queries with no visible keys.
        offset = length - q if bounds == "explicit" else max(0, length - q)
        result.extend(length if bounds == "noncausal" else
                      min(length, max(0, offset + i + 1)) for i in range(q))
    return result


class PagePlan:
    """Host-side oracle and fixed allocation plan; no GPU metadata readback."""

    def __init__(self, case, capacity, prefix_tokens, metadata_mode="gpu-live"):
        self.case = case
        self.capacity = capacity
        self.metadata_mode = metadata_mode
        # Reserve a small growth window, bounded by the fixed declared capacity.
        self.limits = tuple(min(capacity, max(x + 8, 257)) for x in case.kv_lens)
        self.budgets = tuple(pages(x) for x in self.limits)
        # The same logical prefix is copied for independent-layout controls.
        self.logical_prefix_pages = min(prefix_tokens // PAGE,
                                        min(max(0, x // PAGE - 1) for x in case.kv_lens))
        self.shared_pages = self.logical_prefix_pages if case.layout == "shared" else 0
        cursor = self.shared_pages
        self.canonical = []
        for count in self.budgets:
            tail = count - self.shared_pages
            self.canonical.append(list(range(self.shared_pages)) + list(range(cursor, cursor + tail)))
            cursor += tail
        self.pool_pages = max(1, cursor)  # A safe unused allocation for empty KV.
        self.ids_capacity = (len(case.q_lens) * pages(capacity)
                             if metadata_mode == "cpu-capacity" else max(1, sum(self.budgets)))

    def mapping(self, lengths, seed, remap=False):
        if len(lengths) != len(self.limits) or any(
                x < 0 or x > limit for x, limit in zip(lengths, self.limits)):
            raise ValueError("replay lengths exceed the allocated per-request page budget")
        permutation = list(range(self.pool_pages))
        if self.case.layout != "contiguous" or remap:
            random.Random(seed).shuffle(permutation)
        ids = [permutation[p] for row, length in zip(self.canonical, lengths)
               for p in row[:pages(length)]]
        return permutation, ids

    def ids_for_call(self, lengths, compact_ids):
        """CPU capacity uses fixed row strides; GPU live uses compact offsets."""
        if self.metadata_mode == "gpu-live":
            return compact_ids + [-1] * (self.ids_capacity - len(compact_ids))
        # Safe dummy physical page for unused slots; k_end must mask their scores.
        result = [0] * self.ids_capacity
        offset = 0
        width = pages(self.capacity)
        for b, length in enumerate(lengths):
            count = pages(length)
            result[b * width:b * width + count] = compact_ids[offset:offset + count]
            offset += count
        return result


def replay_states(plan):
    base = plan.case.kv_lens
    near_boundary = tuple(min(limit, (127, 128, 129, 255, 256, 257)[i % 6])
                          for i, limit in enumerate(plan.limits))
    return [
        ("shrink-and-page-remap", near_boundary),
        ("grow-after-shrink", plan.limits),
        ("slot-reuse-and-partial-idle", tuple(0 if i % 2 == 0 else x for i, x in enumerate(base))),
        ("all-idle", (0,) * len(base)),
        ("restore", base),
    ]


def workload(case, lengths, ends, ids, pool_pages, capacity, dtype="bf16"):
    total_q = sum(case.q_lens)
    element_bytes = 1 if dtype == "fp8" else 2
    finite_scores = sum(HQ * pages(end) for end in ends)
    q_bytes = total_q * HQ * DIM * element_bytes
    visible_k_tokens = 0
    offset = 0
    for q_len in case.q_lens:
        visible_k_tokens += max(ends[offset:offset + q_len], default=0)
        offset += q_len
    visible_k_bytes = visible_k_tokens * HKV * DIM * element_bytes
    score_fill_bytes = HQ * score_pages(capacity) * total_q * 4
    score_store_bytes = finite_scores * 4
    return {
        "q_shape": [total_q, HQ, DIM], "k_shape": [pool_pages, HKV, PAGE, DIM],
        "score_shape": [HQ, score_pages(capacity), total_q],
        "live_pages_per_request": [pages(x) for x in lengths],
        "unique_referenced_physical_pages": len(set(ids)),
        "useful_causal_qk_flops": 2 * HQ * DIM * sum(ends),
        "full_live_rectangle_qk_flops": 2 * HQ * DIM * sum(
            q * k for q, k in zip(case.q_lens, lengths)),
        "logical_k_bytes_once_per_request": sum(lengths) * DIM * element_bytes,
        "unique_referenced_page_bytes": len(set(ids)) * PAGE * DIM * element_bytes,
        "allocated_k_pool_bytes": pool_pages * PAGE * DIM * element_bytes,
        "score_capacity_bytes": HQ * score_pages(capacity) * total_q * 4,
        "finite_score_bytes": finite_scores * 4,
        "logical_q_read_bytes": q_bytes,
        "logical_visible_k_read_bytes": visible_k_bytes,
        "effective_io_bytes": q_bytes + visible_k_bytes + score_fill_bytes + score_store_bytes,
    }


def effective_bandwidth_tb_s(metrics, latency_us):
    return metrics["effective_io_bytes"] / (latency_us * 1e6) if latency_us > 0 else None


class Inputs:
    def __init__(self, case, capacity, prefix_tokens, seed, device, metadata_mode="gpu-live",
                 dtype="bf16", q_scale=1.0, k_scale=1.0):
        self.case, self.capacity, self.seed, self.device = case, capacity, seed, device
        self.plan = PagePlan(case, capacity, prefix_tokens, metadata_mode)
        self.is_fp8 = dtype == "fp8"
        scalar_type = torch.float8_e4m3fn if self.is_fp8 else torch.bfloat16
        self.q_scale = torch.tensor([q_scale], dtype=torch.float32, device=device) if self.is_fp8 else None
        self.k_scale = torch.tensor([k_scale], dtype=torch.float32, device=device) if self.is_fp8 else None
        self.q = torch.empty((sum(case.q_lens), HQ, DIM), dtype=scalar_type, device=device)
        self.k = torch.empty((self.plan.pool_pages, HKV, PAGE, DIM), dtype=self.q.dtype, device=device)
        self.q_lens = torch.tensor(case.q_lens, dtype=torch.int32, device="cpu")
        self.kv_lens = (torch.full((len(case.q_lens),), capacity, dtype=torch.int32, device="cpu")
                        if metadata_mode == "cpu-capacity" else
                        torch.empty(len(case.q_lens), dtype=torch.int32, device=device))
        self.ends = torch.empty(sum(case.q_lens), dtype=torch.int32, device=device)
        self.ids = torch.empty(self.plan.ids_capacity, dtype=torch.int32, device=device)
        self.update(case.kv_lens, 0)

    def update(self, lengths, revision):
        self.lengths = tuple(lengths)
        self.host_ends = visible_ends(self.case.q_lens, lengths, self.case.bounds)
        permutation, self.host_ids = self.plan.mapping(lengths, self.seed + revision,
                                                       remap=revision != 0)
        generator = torch.Generator(device=self.device).manual_seed(self.seed + revision * 1009)
        if self.is_fp8:
            self.q.copy_(torch.empty(self.q.shape, dtype=torch.bfloat16, device=self.device)
                         .normal_(generator=generator))
        else:
            self.q.normal_(generator=generator)
        # Shared and independent layouts have identical logical Q/K for the
        # same seed/state. Only physical sharing and page placement differ.
        canonical_k = torch.empty(self.k.shape, dtype=torch.bfloat16, device=self.device)
        prefix = torch.empty((self.plan.logical_prefix_pages, HKV, PAGE, DIM),
                             dtype=canonical_k.dtype, device=self.device).normal_(generator=generator)
        for b, row in enumerate(self.plan.canonical):
            n = self.plan.logical_prefix_pages
            prefix_ids = torch.tensor(row[:n], device=self.device, dtype=torch.long)
            canonical_k.index_copy_(0, prefix_ids, prefix)
            tail_generator = torch.Generator(device=self.device).manual_seed(
                self.seed + revision * 1009 + 100000 + b)
            tail = torch.empty((len(row)-n, HKV, PAGE, DIM), dtype=canonical_k.dtype,
                               device=self.device).normal_(generator=tail_generator)
            canonical_k.index_copy_(0, torch.tensor(row[n:], device=self.device,
                                                   dtype=torch.long), tail)
        if not any(self.plan.budgets):
            canonical_k.zero_()
        physical = torch.tensor(permutation, device=self.device, dtype=torch.long)
        if self.is_fp8:
            self.k.view(torch.uint8).index_copy_(0, physical, canonical_k.to(self.k.dtype).view(torch.uint8))
        else:
            self.k.index_copy_(0, physical, canonical_k)
        if self.plan.metadata_mode == "gpu-live":
            self.kv_lens.copy_(torch.tensor(lengths, dtype=torch.int32, device=self.device))
        self.ends.copy_(torch.tensor(self.host_ends, dtype=torch.int32, device=self.device))
        self.ids.copy_(torch.tensor(self.plan.ids_for_call(lengths, self.host_ids),
                                    dtype=torch.int32, device=self.device))

    def call(self, stage1):
        scales = ({"q_scale": self.q_scale, "k_scale": self.k_scale}
                  if getattr(self, "is_fp8", False) else {})
        # This file only ever models decode (q_len == 1 per request) or verify (dspark,
        # q_len == verify_q, or mixed within a ragged batch) shapes; never prefill.
        is_decode = all(q == 1 for q in self.case.q_lens)
        return stage1(self.q, self.k, self.q_lens, self.kv_lens,
                      causal=self.case.bounds != "noncausal", qo_offset=None,
                      kv_indices=self.ids,
                      k_end=self.ends if self.case.bounds == "explicit" else None,
                      max_kv_len=self.capacity if self.plan.metadata_mode == "gpu-live" else None,
                      is_prefill=False, is_decode=is_decode, is_verify=not is_decode,
                      **scales)


def reference(inp, page_chunk):
    """Independent FP32 QK + logical causal mask + page max, memory bounded."""
    result = torch.full((HQ, score_pages(inp.capacity), sum(inp.case.q_lens)),
                        -float("inf"), dtype=torch.float32, device=inp.device)
    q_offset = page_offset = 0
    for q_len, kv_len in zip(inp.case.q_lens, inp.lengths):
        count = pages(kv_len)
        if q_len and count:
            q = inp.q[q_offset:q_offset + q_len].float().permute(1, 0, 2)
            ends = torch.tensor(inp.host_ends[q_offset:q_offset + q_len], device=inp.device)
            for p in range(0, count, page_chunk):
                n = min(page_chunk, count - p)
                physical = torch.tensor(inp.host_ids[page_offset+p:page_offset+p+n],
                                        device=inp.device, dtype=torch.long)
                selected = (inp.k.view(torch.uint8).index_select(0, physical).view(inp.k.dtype)
                            if inp.is_fp8 else inp.k.index_select(0, physical))
                k = selected[:, 0].reshape(n * PAGE, DIM).float()
                logits = torch.matmul(q, k.T)  # [head, query, token], FP32 inputs
                pos = torch.arange(p * PAGE, (p+n) * PAGE, device=inp.device)
                logits.masked_fill_((pos[None, :] >= ends[:, None])[None, :, :], -float("inf"))
                result[:, p:p+n, q_offset:q_offset+q_len] = logits.reshape(
                    HQ, q_len, n, PAGE).amax(-1).transpose(1, 2)
        q_offset += q_len
        page_offset += count
    if inp.is_fp8:
        result *= inp.q_scale * inp.k_scale
    return result


def error_metrics(actual, expected, atol, rtol):
    if actual.shape != expected.shape or actual.dtype != torch.float32:
        raise AssertionError(f"output contract mismatch: {actual.shape}, {actual.dtype}")
    finite = torch.isfinite(expected)
    mask_errors = int((torch.isneginf(actual) != torch.isneginf(expected)).sum().item())
    nan_count = int(torch.isnan(actual).sum().item())
    posinf_count = int(torch.isposinf(actual).sum().item())
    bad = (torch.isneginf(actual) != torch.isneginf(expected)) | torch.isnan(actual) | torch.isposinf(actual)
    a, e = actual[finite], expected[finite]
    max_abs = max_rel = relative_l2 = 0.0
    tolerance_failures = 0
    if e.numel():
        diff = (a - e).abs()
        safe_diff = torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf"))
        max_abs = float(safe_diff.max().item())
        max_rel = float((safe_diff / e.abs().clamp_min(1e-6)).max().item())
        relative_l2 = float((torch.linalg.vector_norm(safe_diff.double()) /
                            torch.linalg.vector_norm(e.double()).clamp_min(1e-12)).item())
        errors = ~torch.isfinite(a) | (diff > atol + rtol * e.abs())
        tolerance_failures = int(errors.sum().item())
        bad[finite] |= errors
    samples = []
    for h, p, q in bad.nonzero()[:5].cpu().tolist():
        samples.append({"index_h_page_q": [h, p, q],
                        "actual": float(actual[h, p, q].item()),
                        "reference": float(expected[h, p, q].item())})
    return {"pass": not (mask_errors or nan_count or posinf_count or tolerance_failures),
            "max_abs": max_abs, "max_rel_denom_floor_1e-6": max_rel,
            "relative_l2_denom_floor_1e-12": relative_l2,
            "negative_inf_mask_errors": mask_errors, "nan_count": nan_count,
            "positive_inf_count": posinf_count, "finite_tolerance_failures": tolerance_failures,
            "samples": samples}


def check_output(inp, output, args, label, checks):
    expected = reference(inp, args.reference_page_chunk)
    metrics = error_metrics(output, expected, args.atol, args.rtol)
    checks.append({"state": label, "kv_lens": list(inp.lengths), **metrics})
    if not metrics["pass"]:
        raise AssertionError(f"{label}: {metrics}")


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    torch.cuda.synchronize()
    return graph, output


def percentile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def flush_bytes(torch_api, device, override_mb):
    if override_mb is not None:
        return int(override_mb * 1024**2) * 2
    size = getattr(torch_api.cuda.get_device_properties(device), "l2_cache_size", 0)
    # Same fallback as official MSA, not a claim about gfx938's physical L2.
    return 2 * (size if size and size > 0 else 256 * 1024**2)


def bench_gpu_time(call, torch_api, device, args):
    """Follow official timing order; flush is outside each measured event pair.

    Like official MSA, calibration includes flush time, so duration parameters
    are iteration-budget targets, not guaranteed measured-kernel durations.
    """
    nbytes = 0 if args.warm_cache else flush_bytes(torch_api, device, args.l2_cache_mb)
    cache_buffer = torch_api.empty(nbytes, device=device, dtype=torch_api.int8) if nbytes else None
    cuda = torch_api.cuda

    def flush():
        if cache_buffer is not None:
            cache_buffer.zero_()

    cuda.synchronize()
    call()
    cuda.synchronize()
    start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        flush()
        call()
    end.record()
    cuda.synchronize()
    estimate_ms = max(start.elapsed_time(end) / 5, 1e-6)
    warmups = args.dry_run_iters or max(1, int(args.dry_run_ms / estimate_ms))
    repeats = args.repeat_iters or max(1, int(args.repeat_ms / estimate_ms))
    for _ in range(warmups):
        flush()
        call()
    cuda.synchronize()
    starts = [cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [cuda.Event(enable_timing=True) for _ in range(repeats)]
    cuda.synchronize()
    for begin, finish in zip(starts, ends):
        flush()
        begin.record()
        call()
        finish.record()
    cuda.synchronize()
    return [begin.elapsed_time(finish) for begin, finish in zip(starts, ends)], nbytes


def event_times(call, args):
    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Initialize event resources before measuring.
    start.record()
    end.record()
    end.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.samples):
        start.record()
        for _ in range(args.inner):
            output = call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / args.inner)
    return {"mean_us": statistics.mean(times), "p50_us": percentile(times, .5),
            "p90_us": percentile(times, .9), "p99_us": percentile(times, .99),
            "min_us": min(times), "sample_us_per_call": times,
            "timing_baseline_allocated_bytes": baseline,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def summarize_trace(events, calls):
    groups = defaultdict(list)
    for event in events:
        if "kernel" in str(event.get("cat", "")).lower() and event.get("ph") == "X":
            groups[event["name"]].append(float(event["dur"]))
    compute = [name for name in groups if "msa128_stage1_page_max" in name]
    rows = [{"name": name, "count": len(values), "total_us": sum(values),
             "mean_us_per_launch": statistics.mean(values),
             "sum_us_per_stage1_call": sum(values) / calls}
            for name, values in sorted(groups.items())]
    return {"stage1_compute_us_per_call": sum(sum(groups[x]) for x in compute) / calls,
            "all_kernel_duration_sum_us_per_call": sum(sum(x) for x in groups.values()) / calls,
            "compute_names": compute, "kernels": rows}


def profile(call, args, label):
    # Separate profiler pass: instrumentation time is never used as event time.
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(args.profile_calls):
            output = call()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(prefix="stage1-trace-") as temporary:
        path = Path(temporary) / "trace.json"
        if args.trace_dir:
            args.trace_dir.mkdir(parents=True, exist_ok=True)
            path = args.trace_dir / f"{label}.json"
        prof.export_chrome_trace(str(path))
        summary = summarize_trace(json.loads(path.read_text(encoding="utf-8"))["traceEvents"],
                                  args.profile_calls)
    if not summary["kernels"]:
        raise RuntimeError("Profiler returned no GPU kernel events; use a Kineto-enabled DTK/PyTorch build")
    if not summary["compute_names"]:
        raise RuntimeError("Profiler did not observe a Stage1 compute kernel; inspect the trace")
    return summary


def execute_case(case, args, stage1, row, case_seed):
    device = torch.device(f"cuda:{args.device}")
    inp = Inputs(case, args.capacity, args.shared_prefix, case_seed, device, args.metadata_mode,
                 args.dtype, args.q_scale, args.k_scale)
    row["workload"] = workload(case, inp.lengths, inp.host_ends, inp.host_ids,
                               inp.plan.pool_pages, args.capacity, args.dtype)
    row["shared_prefix_pages"] = inp.plan.shared_pages
    row["tensor_layouts"] = {name: {"shape": list(t.shape), "stride": list(t.stride()),
                                       "dtype": str(t.dtype), "device": str(t.device),
                                       "storage_offset": t.storage_offset()}
                             for name, t in (("q", inp.q), ("k", inp.k), ("q_lens", inp.q_lens),
                                             ("kv_lens", inp.kv_lens), ("k_end", inp.ends), ("ids", inp.ids))}
    call = lambda: inp.call(stage1)
    row["checks"], row["timings"] = [], {}
    output = call()
    torch.cuda.synchronize()
    if not args.skip_check:
        check_output(inp, output, args, "eager-base", row["checks"])
    if args.one_launch:
        row["status"] = "unchecked" if args.skip_check else "pass"
        return
    del output
    modes = ("eager", "graph") if args.mode == "both" else (args.mode,)
    for mode in modes:
        graph = graph_output = None
        runner = call
        if mode == "graph":
            if not sum(case.q_lens) or not score_pages(args.capacity):
                row.setdefault("skipped_modes", {})[mode] = (
                    "zero-size output: eager checked; no GPU graph body to benchmark")
                continue
            graph, graph_output = capture(call)
            graph.replay()
            if not args.skip_check:
                check_output(inp, graph_output, args, "graph-base", row["checks"])
                addresses = [x.data_ptr() for x in (inp.q, inp.k, inp.ids, inp.kv_lens, inp.ends, graph_output)]
                for revision, (label, lengths) in enumerate(replay_states(inp.plan), 1):
                    inp.update(lengths, revision)
                    graph.replay()
                    check_output(inp, graph_output, args, label, row["checks"])
                    # Compare eager on precisely the same mutated inputs too.
                    eager_output = call()
                    torch.testing.assert_close(graph_output, eager_output, atol=args.atol, rtol=args.rtol)
                    del eager_output
                    assert addresses == [x.data_ptr() for x in
                                         (inp.q, inp.k, inp.ids, inp.kv_lens, inp.ends, graph_output)]
                if inp.is_fp8:
                    inp.update(case.kv_lens, 0)
                    scale_addresses = (inp.q_scale.data_ptr(), inp.k_scale.data_ptr())
                    inp.q_scale.fill_(0.5)
                    inp.k_scale.fill_(3.0)
                    graph.replay()
                    check_output(inp, graph_output, args, "graph-updated-fp8-scales", row["checks"])
                    assert scale_addresses == (inp.q_scale.data_ptr(), inp.k_scale.data_ptr())
                    inp.q_scale.fill_(args.q_scale)
                    inp.k_scale.fill_(args.k_scale)
            # Restore seed, Q/K, page mapping, lengths and bounds before timing.
            inp.update(case.kv_lens, 0)
            graph.replay()
            if not args.skip_check:
                check_output(inp, graph_output, args, "graph-original-inputs-restored", row["checks"])
            runner = graph.replay
        timing = None
        if not args.check_only:
            if args.timing == "official":
                samples, nbytes = bench_gpu_time(runner, torch, device, args)
                times = [x * 1000 for x in samples]
                timing = {"mean_us": statistics.mean(times), "p50_us": percentile(times, .5),
                          "p90_us": percentile(times, .9), "p99_us": percentile(times, .99),
                          "min_us": min(times), "std_us": statistics.pstdev(times),
                          "sample_us_per_call": times, "flush_mib": nbytes / 1024**2}
            else:
                timing = event_times(runner, args)
                timing["std_us"] = statistics.pstdev(timing["sample_us_per_call"])
            timing["useful_qk_tflops"] = (row["workload"]["useful_causal_qk_flops"] /
                                          (timing["p50_us"] * 1e6) if timing["p50_us"] > 0 else None)
            timing["effective_tb_s"] = effective_bandwidth_tb_s(row["workload"], timing["p50_us"])
            row["timings"][mode] = timing
        if args.profile and timing is not None and sum(case.q_lens) and max(case.kv_lens):
            timing["profile"] = profile(runner, args, f"{row['case_index']:04d}-{case.name}-{case.layout}-{mode}")
            compute_us = timing["profile"]["stage1_compute_us_per_call"]
            timing["useful_qk_tflops_per_compute_time"] = (
                row["workload"]["useful_causal_qk_flops"] / (compute_us * 1e6)
                if compute_us > 0 else None)
        del runner, graph_output, graph
    row["status"] = "unchecked" if args.skip_check else "pass"


def planned_row(case, args, index):
    plan = PagePlan(case, args.capacity, args.shared_prefix, args.metadata_mode)
    _, ids = plan.mapping(case.kv_lens, args.seed)
    return {"type": "case", "case_index": index, "seed": args.seed, **asdict(case),
            "dtype": args.dtype, "kernel": args.fp8_kernel if args.dtype == "fp8" else args.kernel,
            "q_scale": args.q_scale, "k_scale": args.k_scale,
            "shared_prefix_pages": plan.shared_pages,
            "metadata_mode": args.metadata_mode,
            "page_table_width": args.page_table_width,
            "declared_capacity_tokens": args.capacity,
            "pre_kv_lens": [max(0, k-q) for k, q in zip(case.kv_lens, case.q_lens)],
            "k_end": visible_ends(case.q_lens, case.kv_lens, case.bounds),
            "global_concurrency_dp8": len(case.q_lens) * 8,
            "remaining_headroom_tokens": [args.capacity-k for k in case.kv_lens],
            "workload": workload(case, case.kv_lens,
                                 visible_ends(case.q_lens, case.kv_lens, case.bounds),
                                 ids, plan.pool_pages, args.capacity, args.dtype)}


def print_summary(rows, planned, args):
    kernel = args.fp8_kernel if args.dtype == "fp8" else args.kernel
    print(f"Stage1 {args.dtype.upper()} 4:1 D128 | kernel={kernel} | {args.metadata_mode} | "
          f"capacity={args.capacity} | page_table_width={args.page_table_width}")
    if args.timing == "official":
        print("Timing: official MSA events, " + ("warm cache" if args.warm_cache else "L2 flush before each iteration") +
              f" | warmup/measure targets={args.dry_run_ms:g}/{args.repeat_ms:g} ms")
    else:
        print(f"Timing: fixed MSA events, warm cache | warmup/samples/inner={args.warmup}/{args.samples}/{args.inner}")
    print(f"{'B':>2} {'Q':>2} {'Pre KV':>15} {'Layout':<7} {'Mode':<5} {'Status':<9} "
          f"{'Median ms':>10} {'Std ms':>10} {'QK TF/s':>9} {'TB/s':>9} {'MaxAbs':>9} {'N':>6}")
    display_rows = []
    requested_modes = ("eager", "graph") if args.mode == "both" else (args.mode,)
    for row in rows:
        modes = ("--",) if row["status"] == "fail" else requested_modes
        for mode in modes:
            timing = row.get("timings", {}).get(mode, {})
            checks = row.get("checks", [])
            pre = row["pre_kv_lens"]
            length = str(pre[0]) if len(set(pre)) == 1 else f"{min(pre)}..{max(pre)}"
            qs = row["q_lens"]
            query = str(qs[0]) if len(set(qs)) == 1 else f"{min(qs)}..{max(qs)}"
            values = [timing.get("p50_us"), timing.get("std_us"), timing.get("useful_qk_tflops"),
                      max((c["max_abs"] for c in checks), default=None)]
            values[:2] = [v / 1000 if v is not None else None for v in values[:2]]
            cells = [f"{v:.{digits}f}" if v is not None else "--"
                     for v, digits in zip(values, (6, 6, 3, 5))]
            samples = len(timing["sample_us_per_call"]) if "sample_us_per_call" in timing else "--"
            bandwidth = timing.get("effective_tb_s")
            bandwidth_text = f"{bandwidth:.3f}" if bandwidth is not None else "--"
            status = "SKIP" if mode in row.get("skipped_modes", {}) else row["status"].upper()
            print(f"{len(pre):>2} {query:>2} {length:>15} {row['layout']:<7} {mode:<5} {status:<9} "
                  f"{cells[0]:>10} {cells[1]:>10} {cells[2]:>9} {bandwidth_text:>9} {cells[3]:>9} {samples:>6}")
            display_rows.append((row, mode))
    for i, (row, mode) in enumerate(display_rows, 1):
        if row.get("error"):
            print(f"FAIL row {i}: {' '.join(row['error'].split())[:240]}")
        if mode in row.get("skipped_modes", {}):
            print(f"SKIP row {i}: {row['skipped_modes'][mode]}")
        prof = row.get("timings", {}).get(mode, {}).get("profile")
        if prof:
            print(f"Profile row {i}: compute={prof['stage1_compute_us_per_call']:.3f} us (separate profiler pass)")
    sizes = sorted({t["flush_mib"] for row in rows for t in row.get("timings", {}).values()
                    if "flush_mib" in t})
    if sizes:
        print(f"Flush buffer MiB: {sizes}. Flush time excluded from measured samples.")
    print("Scope: Stage1 API/graph, including its metadata/fill; excludes input preparation and reference.")
    print("TB/s: effective (Q once + visible K once/request + score fill + valid score stores) / median latency; "
          "decimal TB, excludes metadata/reloads, counts shared K per request; not measured HBM traffic.")
    if args.dtype == "bf16" and args.kernel == "v6_pair":
        print("Pair dispatch: cpu-capacity B=6/8 with 8Q/request; other cases use unpaired BM64.")
    if args.dry_run:
        print("Dry run only; nothing executed.")


def parse_args(argv=None, *, dtype, default_timing="official", default_mode="graph"):
    parser = argparse.ArgumentParser(
        description=f"Stage1 {dtype.upper()} decode correctness and performance benchmark."
    )
    parser.add_argument("--suite", choices=("framework", "quick", "correctness", "sweep"), default="framework")
    parser.add_argument("--q-lens", type=numbers)
    parser.add_argument("--kv-lens", type=numbers, help="legacy: live lengths INCLUDING verify Q")
    parser.add_argument("--pre-kv-lens", type=numbers, help="custom per-request lengths BEFORE this round")
    parser.add_argument("--pre-lengths", type=numbers, default=(147456,), help="framework suite: pre-round length sweep")
    parser.add_argument("--verify-q", type=int, default=8)
    parser.add_argument("--metadata-mode", choices=("cpu-capacity", "gpu-live"), default="cpu-capacity")
    parser.add_argument("--batches", type=numbers, default=(4, 8))
    parser.add_argument("--queries", type=numbers, default=(8, 1))
    parser.add_argument("--lengths", type=numbers, default=(4096, 16384, 65536, 131072, 147456, 148480))
    parser.add_argument("--layouts", nargs="+", choices=("contiguous", "random", "shared"), default=["shared", "random"])
    parser.add_argument("--bounds", choices=("explicit", "inferred", "noncausal"), default="explicit",
                        help="for custom cases; standard suites use per-query k_end")
    capacity_group = parser.add_mutually_exclusive_group()
    capacity_group.add_argument("--page-table-width", type=int,
                                help="actual fixed pages/request, INCLUDING reserved headroom; defaults to 1280 when neither capacity option is supplied")
    capacity_group.add_argument("--capacity", type=int,
                                help="explicit fixed token capacity; cpu-capacity requires page alignment")
    parser.add_argument("--shared-prefix", type=int, default=131072)
    parser.set_defaults(dtype=dtype)
    if dtype == "fp8":
        parser.add_argument("--fp8-kernel", choices=("default", "v1"), default="default",
                            help="decode/verify FP8 kernel selector")
        parser.add_argument("--q-scale", type=float, default=1.0)
        parser.add_argument("--k-scale", type=float, default=1.0)
    else:
        parser.add_argument("--kernel", choices=("default", "v4", "v5", "v6", "v6_64", "v6_pair", "v7", "v8", "v9"),
                            default="v8", help="BF16 kernel selector")
        parser.set_defaults(q_scale=1.0, k_scale=1.0)
    parser.add_argument("--mode", choices=("eager", "graph", "both"), default=default_mode)
    parser.add_argument("--timing", choices=("official", "events"), default=default_timing)
    parser.add_argument("--dry-run-ms", type=float, default=100)
    parser.add_argument("--repeat-ms", type=float, default=1000)
    parser.add_argument("--dry-run-iters", type=int)
    parser.add_argument("--repeat-iters", type=int)
    parser.add_argument("--warm-cache", action="store_true")
    parser.add_argument("--l2-cache-mb", type=float)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--atol", type=float, default=.01)
    parser.add_argument("--rtol", type=float, default=.001)
    parser.add_argument("--reference-page-chunk", type=int, default=32)
    parser.add_argument("--skip-check", action="store_true", help="performance only; results marked unchecked")
    parser.add_argument("--check-only", action="store_true", help="correctness and graph mutations, without timing")
    parser.add_argument("--one-launch", action="store_true", help="one native call per case; use with --skip-check for external profiling")
    parser.add_argument("--profile", action="store_true", help="extra Kineto pass to separate compute/metadata/fill kernels")
    parser.add_argument("--profile-calls", type=int, default=5)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print cases without importing torch")
    args = parser.parse_args(argv)
    for name in ("dry_run_ms", "repeat_ms", "q_scale", "k_scale"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for name in ("dry_run_iters", "repeat_iters", "l2_cache_mb"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.page_table_width is None and args.capacity is None:
        args.page_table_width = 1280
    if args.page_table_width is not None:
        args.capacity = args.page_table_width * PAGE
    else:
        args.page_table_width = pages(args.capacity)
    if args.verify_q <= 0:
        parser.error("--verify-q must be positive")
    if args.metadata_mode == "cpu-capacity" and args.capacity % PAGE:
        parser.error("cpu-capacity requires a page-aligned capacity")
    if args.capacity < 0 or args.shared_prefix < 0 or args.warmup < 0 or args.device < 0:
        parser.error("capacity, shared-prefix, warmup and device must be nonnegative")
    if any(x <= 0 for x in (args.samples, args.inner, args.profile_calls, args.reference_page_chunk)):
        parser.error("samples, inner, profile-calls and reference-page-chunk must be positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    if any(x == 0 for x in args.batches + args.queries):
        parser.error("sweep batches/queries must be positive; use custom lengths for idle cases")
    if args.skip_check and args.check_only:
        parser.error("--skip-check conflicts with --check-only")
    return args


def make_cases(args):
    cases = cases_from_args(args)
    if args.suite == "framework" and args.q_lens is None and args.kv_lens is None:
        if any(k - q < args.shared_prefix for c in cases for q, k in zip(c.q_lens, c.kv_lens)):
            raise ValueError("framework cases require at least the configured cached prefix")
    return cases


def configure_kernel(args):
    # This file never calls with is_prefill=True (see Inputs.call), so fp8 always
    # routes through the decode/verify kernel and its own env var.
    if args.dtype == "fp8":
        os.environ.pop("MSA_STAGE1_KERNEL", None)
        name, version = "MSA_STAGE1_DECODE_FP8_KERNEL", args.fp8_kernel
    else:
        os.environ.pop("MSA_STAGE1_DECODE_FP8_KERNEL", None)
        name, version = "MSA_STAGE1_KERNEL", args.kernel
    if version == "default":
        os.environ.pop(name, None)
    else:
        os.environ[name] = version


def run_decode(argv=None, *, dtype, default_timing="official", default_mode="graph"):
    args = parse_args(argv, dtype=dtype, default_timing=default_timing, default_mode=default_mode)
    cases = make_cases(args)
    if args.dry_run:
        rows = [dict(planned_row(case, args, index), status="planned")
                for index, case in enumerate(cases)]
        print_summary(rows, len(cases), args)
        return 0
    # The native selector is static after the first call: one version per process.
    configure_kernel(args)
    global torch
    import torch
    from msa_test_utils import msa_gfx938_available
    if not msa_gfx938_available(args.device):
        return 0
    import msa
    from csv_generate import _append_csv, _reset_csv

    write_csv = not (args.check_only or args.one_launch)
    if write_csv:
        _reset_csv(f"test_msa128_stage1_decode_{dtype}.csv")
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    failures = 0
    rows = []
    for index, case in enumerate(cases):
        row = planned_row(case, args, index)
        try:
            with torch.inference_mode():
                execute_case(case, args, msa.msa128_stage1_page_max, row, args.seed)
        except Exception as exc:
            failures += 1
            row.update(status="fail", error=str(exc))
            stop_after_failure = args.fail_fast or not isinstance(exc, AssertionError)
        rows.append(row)
        if write_csv and row["status"] != "fail":
            for mode, timing in row["timings"].items():
                bandwidth = timing["effective_tb_s"]
                _append_csv({
                    "dtype": dtype,
                    "kernel": row["kernel"],
                    "case": case.name,
                    "batch": len(case.q_lens),
                    "q_lens": json.dumps(case.q_lens),
                    "kv_lens": json.dumps(case.kv_lens),
                    "layout": case.layout,
                    "bounds": case.bounds,
                    "metadata_mode": args.metadata_mode,
                    "page_table_width": args.page_table_width,
                    "q_scale": args.q_scale,
                    "k_scale": args.k_scale,
                    "mode": mode,
                    "timing": args.timing,
                    "status": row["status"],
                    "time_ms": timing["p50_us"] / 1000,
                    "p90_us": timing["p90_us"],
                    "p99_us": timing["p99_us"],
                    "tflops": timing["useful_qk_tflops"],
                    "gbps": None if bandwidth is None else bandwidth * 1000,
                })
        # A GPU execution error can poison the context; do not continue it.
        if row["status"] == "fail" and stop_after_failure:
            break
    print_summary(rows, len(cases), args)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_decode(dtype="bf16"))
