# gfx946 MSA2 Stage1 prefill

The isolated build registers the following operations in torch.ops.msa2 using the CUDA dispatch key of the HIP PyTorch build.

| Operation | Inputs and outputs |
|---|---|
| stage1_compress(raw, u, tasks, k, sf, split=True) | raw BF16 [T,128] or [T,1,128], u BF16 [128], tasks int64 [N,2] (raw start token, physical output block). Mutates caller-owned k and sf. |
| stage1_expand_k4(k, sf, tasks, workspace, split=True) | tasks int64 [N,2] (physical source block, workspace destination block). Mutates E4M3FN workspace [pages,32,128]. |
| stage1_prefill_score(q, k, sf, pages, request, position, stride, init=1, recent=9, sm_scale=1/sqrt(128), q_scale=None) | q E4M3FN [R,16,128], k E4M3FN [pages,32,128], pages int32 [B,capacity], request and position int32 [R]. Returns FP32 [R,stride] scores and int32 [R] visible lengths. |

Use contiguous tensors on the same device. Each page represents 128 original tokens and contains 32 centers. For Q8K8, k stores E4M3FN [pages,32,128] and sf stores FP32 [pages,32]. For Q8K4, k stores uint8 [pages,32,64] and sf stores E4M3FN bytes in uint8 [pages,2,32,4] (split) or [pages,32,8] (natural). Pass sf=None to score expanded K4. Pass q_scale only for the optional device FP32 [1] extension. Masked scores are negative infinity for Q8K8 and -1e30 for Q8K4.

Provide a valid physical page mapping and valid row request/position metadata. The stride must cover the largest visible block count. In each compression or conversion launch all live destination blocks must be unique and exclusively writable. Negative task pairs are padding. Enqueue cache updates and consumers on one stream, or order their streams with events. Each score wave uses native gfx946 FP8 MMAC on four blocks, with a direct register load and shuffle reduction. It uses no cross-wave barriers or LDS. Consecutive waves read adjacent centers of the same query. The initial dispatch uses ordinary HIP launch across the logical device. Die pinning and dispatch thresholds require separate measurements.

The Python helper msa/msa2_stage1_prefill.py contains the per-request work preparation and bounded score generator. Pass saved raw tail followed by the new chunk for each request. raw_offsets mark the start of each request segment in the packed input, accepted counts precede the chunk, seq_lens include the incoming chunk, and max_new_blocks is a host capacity covering all newly completed blocks in the batch. Consume the generator inside the run; it performs the cache writes on first iteration. All K4 conversion tasks must be complete by the time scores are consumed.

Run in the target container with its matching torch and hipcc. In the staged 130 directory the local runtime contains the libunwind.so.8 dependency and include contains gflags/glog headers.

```bash
export LD_LIBRARY_PATH="$PWD/runtime:${LD_LIBRARY_PATH:-}"
export CPLUS_INCLUDE_PATH="$PWD/runtime/include:${CPLUS_INCLUDE_PATH:-}"
bash csrc/gfx94/msa2/stage1/prefill/build.sh
python -m pytest -q tests/msa2_test/{acc,func}/test_946_stage1_prefill_*.py
python tests/msa2_test/benchmark/test_946_stage1_prefill_q8k8_benchmark.py --rows 256 --blocks 512
```

Run GPU commands under the assigned GPU lock after checking host utilization and KFD processes. For integrated builds, include stage1_prefill.cu in the gfx946 target once; the translation unit contains its TORCH_LIBRARY_FRAGMENT and TORCH_LIBRARY_IMPL registrations. Its standalone build does not edit the legacy 938 build.
