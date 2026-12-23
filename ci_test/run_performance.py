"""Benchmark gfx938 MSA and MSA2 and collect the CSV files."""
from _runner import run

DECODE = "--suite sweep --batches 4,8 --queries 1,8 --lengths 4096,147456 --skip-check"
MSA = [
    "test_msa128_stage1_prefill_bf16_bench.py --fw",
    "test_msa128_stage1_prefill_fp8_acc_bench.py",
    f"test_msa128_stage1_decode_bf16.py {DECODE}",
    f"test_msa128_stage1_decode_fp8.py {DECODE}",
    "benchmark_msa128_stage2.py --suite quick --k-end both --output both --csv stage2.csv",
    "benchmark_msa128_paged_attention.py --suite quick --csv paged_attention.csv",
    "test_msa128_sparse_prefill.py",
    "test_msa128_sparse_decoding.py",
    "test_msa128_fp8_prefill.py",
    "test_msa128_fp8_decode.py",
]
MSA2 = [
    "benchmark_msa2_stage1_fp8.py --suite framework --csv stage1.csv",
    "benchmark_msa2_stage2.py --phase prefill --batch 1 --q-len 1024 --kv-tokens 16384 "
    "--include-score --csv stage2_prefill.csv",
    "benchmark_msa2_stage2.py --phase decode --batch 4 --q-len 1 --kv-tokens 16384 "
    "--include-score --csv stage2_decode.csv",
    "benchmark_msa2_stage3_fp8.py --phase both --indices stage2 --splits 0 --csv stage3.csv",
]

if __name__ == "__main__":
    run("performance", MSA, MSA2)
