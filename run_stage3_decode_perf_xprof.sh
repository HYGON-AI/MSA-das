#!/usr/bin/env bash
# fp8
/opt/rocm-6.3.3/bin/xprof --sections speed_of_light,memory_workload,memory_chart,occupancy,instruction_statistics,compute_workload,wave_state,cache_counter,umc_statistics,utcl2_statistics --output-dir out --enable-sqtt --target-se 1 --target-cu 1  \
--kernels msa_decode_nopage_64_h4_splitkv_fp8 \
python tests/msa_test/test_msa128_fp8_decode_perf_xprof.py --b 8 --s_q 8 --s_k 147456 --splits 2

# bf16
# /opt/rocm-6.3.3/bin/xprof --sections speed_of_light,memory_workload,memory_chart,occupancy,instruction_statistics,compute_workload,wave_state,cache_counter,umc_statistics,utcl2_statistics --output-dir out --enable-sqtt --target-se 1 --target-cu 1  \
# --kernels flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4_splitkv \
# python tests/msa_test/test_msa128_sparse_decoding_perf.py --b 8 --s_q 8 --s_k 147456 --splits 2