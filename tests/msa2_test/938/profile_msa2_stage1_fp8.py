"""Launch exactly one gfx938 MSA2 Stage1 kernel for xprof."""

import argparse

from benchmark_msa2_stage1_fp8 import BLOCK, CENTERS, DIM, HEADS, PAGE, add_scale_option, ceil_div, scales_per_page
from suite_entry import use_local_msa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scale_option(parser)
    parser.add_argument("--phase", choices=("prefill", "decode", "compress"), required=True)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--s_q", type=int, required=True, help="New tokens per request")
    parser.add_argument("--s_k", type=int, required=True, help="KV length after appending")
    args = parser.parse_args()
    batch, sq, sk = args.b, args.s_q, args.s_k
    if batch < 1 or not 1 <= sq <= sk:
        parser.error("Expected B >= 1 and 1 <= S_Q <= S_K")

    use_local_msa()
    import torch
    import msa

    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise SystemExit("Select a gfx938 GPU with HIP_VISIBLE_DEVICES")
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch != "gfx938":
        raise SystemExit("Select a gfx938 GPU with HIP_VISIBLE_DEVICES")

    # Generate inputs on CPU to keep setup kernels out of the trace.
    generator = torch.Generator().manual_seed(2026)

    def rand(shape, dtype):
        return torch.randn(shape, generator=generator).to(dtype).to(device)

    width = ceil_div(sk, PAGE)
    pages = torch.arange(batch * width, dtype=torch.int32).view(batch, width).to(device)
    offsets = (torch.arange(batch + 1, dtype=torch.int32) * sq).to(device)
    cache_shape = (batch * width, PAGE // BLOCK * CENTERS, DIM)
    scale_shape = (batch * width, scales_per_page(args.scale_dim))
    fp8 = torch.float8_e4m3fn
    if args.phase == "compress":
        raw = rand((batch * sq, DIM), torch.bfloat16)
        probe = rand((DIM,), torch.bfloat16)
        tail = rand((batch, BLOCK, DIM), torch.bfloat16)
        past = torch.full((batch,), sk - sq, dtype=torch.int32).to(device)
        cache = torch.empty(cache_shape, dtype=fp8, device=device)
        scales = torch.empty(scale_shape, dtype=torch.float32, device=device)
        msa.msa2_stage1_compress_fp8(
            raw, probe, offsets, past, pages, tail, cache, scales, max_new_tokens=sq,
        )
    else:
        # A synthetic FP8 cache lets Score run without a Compress dispatch.
        q = rand((batch * sq, HEADS, DIM), fp8)
        cache = rand(cache_shape, fp8)
        scales = torch.ones(scale_shape, dtype=torch.float32).to(device)
        lengths = torch.full((batch,), sk, dtype=torch.int32).to(device)
        msa.msa2_stage1_block_max_fp8(
            q, cache, scales, offsets, lengths, pages, max_kv_len=sk, is_prefill=args.phase == "prefill",
        )
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
