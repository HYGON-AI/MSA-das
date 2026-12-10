# MSA-das

MSA-das implements MiniMax Sparse Attention on Hygon HCU using PyTorch and AICC.
The Python package is `msa`. Stage3 takes 128-dimensional Q, K and V,
64 query heads and 2048 token indices per KV head. BF16 supports 1 or 4 KV
heads. FP8 E4M3FN Stage3 uses 4 KV heads and per-tensor scales.

## Upstream

MSA-das is derived from the MiniMax Sparse Attention (MSA) reference project.

- Upstream repository: https://github.com/MiniMax-AI/MSA.git
- Upstream branch: `main`
- Upstream commit: `80434d7f67877c6570ca19cac444b84bc9855dac`
- Upstream license: MIT

Modified by Hygon Information Technology Co., Ltd.

## Pipeline

1. **Stage1** `msa128_stage1_page_max` — per page, `max_t (q·k)` over the
   visible tokens. Returned **unscaled**; `sm_scale` is applied downstream.
2. **Stage2** `msa128_stage2_topk_select` — pick 16 pages per Q, ascending
   page ids, `-1` padding.
3. **Expand** `msa128_expand_block_indexes` — page ids → 2048 token-level
   indices, applying the causal / seqused masks and the page-table remap.
4. **Stage3** — sparse attention over the expanded token indices.

Stage1, Stage2 and Expand are in `msa/msa_interface.py`. Stage3 prefill
(`flash_mla_sparse_fwd`) and decode (`flash_mla_with_kvcache`) are in
`msa/stage3_interface.py`. The device kernels live in `csrc/gfx93/msa/`.
The build also needs the shared headers in `csrc/kerutils/` and
`csrc/gfx93/prefill/sparse/dsa_mls/legacy/`.

## Build on the server

Use a Linux DTK environment with HIP-enabled PyTorch, AICC on `PATH`, and a
C++20 host compiler. Stage1 and the full MSA test suite target gfx938.

This project uses [HYTLASS 0.2.0](https://github.com/HYGON-AI/hytlass). The
`csrc/hytlass` submodule is pinned to
`e34ce4433f58f2b814ab03d0c15a91b0fd8b3a3d`. Initialize it from the repository root:

```bash
git submodule update --init -- csrc/hytlass
```

For an offline build, set `MSA_HYTLASS_DIR` to a checkout of that revision with
`include/hytlass/hytlass.h` and `include/hute/tensor.hpp`. See
[third-party notices](THIRD_PARTY_NOTICES.md) for its source and license.

```bash
# First build after removing the old FlashMLA sources
FULL=1 bash build_inplace.sh
python3 -c "import msa.cuda as c; print(c.__file__)"
```

Use `bash build_inplace.sh` for subsequent builds or `bash build_wheel.sh` to
write a wheel to `dist/`. Set `PYTHON` to select the build interpreter.
The wheel name starts with `msa-` and its version includes
`msa.opt<MSA_BUILD_OPT>.dtk<DTK version>`. The default build label is 0.
`MSA_LOCAL_VERSION` adds an optional local version component.

## Run the tests

For an in-place build, put the repository root on the Python import path so
the standalone scripts and their child processes load the extension just built:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 tests/msa_test/run_msa128_correctness.py --fail-fast
python3 tests/msa_test/run_msa_ci.py --dry-run
MSA128_CORRECTNESS_ONLY=1 python3 tests/msa_test/run_msa_ci.py
```

The first command after the export runs the four Stage3 regression scripts.
The CI runner discovers `tests/msa_test/test_*.py` (including standalone
performance probes) and writes per-script logs and `msa_ci.xml` under
`tests/msa_test/results/`. Use a gfx938 server for full coverage. The tests
use the matching Triton build, NumPy and Rich.

GitLab CI tests the built wheel on merge requests targeting the default branch.
The existing internal runner image and AICC installer have defaults in
`.gitlab-ci.yml`. Override `HARBOR_SITE` and `AICC_BASE_URL` through GitLab
CI variables when using a different environment.

## Kernel selection on gfx938

| Variable | Values | Default |
| --- | --- | --- |
| `MSA_STAGE1_KERNEL` (BF16 prefill) | `v10`, `v6`, `v6_64`, `v6_pair` | `v10` |
| `MSA_STAGE1_KERNEL` (BF16 decode/verify) | `v7`, `v8`, `v9` | `v8` |
| `MSA_STAGE1_FP8_KERNEL` (prefill) | `v1`, `v2`, `v4`, `v6`, `v7`, `v8`, `v9`, `v10`; versions 7–10 also accept the `prof` suffix | `v8` |
| `MSA_STAGE1_FP8_PAGES` (versions 8–10) | `4`, `8`, `16`, `32` | Selected per launch |
| `MSA_STAGE1_DECODE_FP8_KERNEL` | `v1` | `v1` |
| `MSA128_FP8_PREFILL_KERNEL` | `v1`, `v2` | `v2` |
| `MSA128_FP8_PREFILL_SLOTS` (Stage3 v2) | `2` fits the current LDS allocation | `2` |
| `FLASH_MLA_BF16_MSA_FORCE_SPLITS` (Stage3 decode) | 64:1 uses `1`; 64:4 BF16 supports `1,2,4,8,16,32` and FP8 supports `1,2,4,8,16` | Selected per launch |

Stage3 prefill returns BF16 output and FP32 maximum logits and LSE. Decode
returns BF16 output and FP32 LSE in `[batch, heads, query_length]` order.
