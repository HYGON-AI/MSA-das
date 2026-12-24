"""Run gfx938 MSA and MSA2 correctness tests."""
from _runner import run

# MSA Decode has its own switches, independent of MSA128_CORRECTNESS_ONLY.
DECODE = "--suite correctness --check-only"
MSA = [
    "test_msa128_stage1_dispatch.py",
    "test_msa128_stage1_prefill_bf16_acc.py",
    "test_msa128_stage1_prefill_fp8_acc_bench.py",
    f"test_msa128_stage1_decode_bf16.py {DECODE}",
    f"test_msa128_stage1_decode_fp8.py {DECODE}",
    "test_msa128_stage1_verify.py",
    "test_msa128_stage1_graph.py",
    "test_msa128_stage2.py",
    "test_msa128_live_topk.py",
    "test_msa128_expand.py",
    "test_msa128_sparse_prefill.py",
    "test_msa128_sparse_decoding.py",
    "test_msa128_splitkv.py",
    "test_msa_prefill_chunked.py",
    "test_msa128_paged_prefill.py",
    "test_msa128_verify.py",
    "test_msa128_fp8_prefill.py",
    "test_msa128_fp8_decode.py",
    "test_msa128_fp8_prefill_graph.py",
    "test_msa128_fp8_default_splits.py",
    "test_msa128_fp8_split_policy.py",
    "test_msa128_fp8_prefix.py",
    "test_msa128_fp8_index_check.py",
    "test_msa128_fp8_triton.py",
]
MSA2 = [
    "test_msa2_stage1_prefill_fp8.py",
    "test_msa2_stage1_decode_fp8.py",
    "test_msa2_stage2.py",
    "test_msa2_stage3_prefill_fp8.py",
    "test_msa2_stage3_decode_fp8.py",
]

if __name__ == "__main__":
    run("accuracy", MSA, MSA2)
