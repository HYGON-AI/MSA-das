# gfx946 Stage2

Both prefill and decode use the same dispatcher operators on the current HIP
stream. Add `csrc/gfx94/msa2/stage2/topk.cu` to the gfx946 extension source
list. Importing the compiled extension registers both operations.

```python
torch.ops.msa2.stage2_select_out(scores, visible, 1, 9, ids, lengths)
torch.ops.msa2.stage2_expand_out(ids, lengths, tokens)
```

Allocate separate output tensors on the score device. Scores are FP32 [R,S]
with unit column stride and S <= 65536. All other tensors are contiguous int32.
Visible and lengths have shape [R], ids [R,128], and tokens [R,2048]. Valid
length is min(visible,128). Forced prefix and local suffix are inclusive of
the frontier in the sense that the suffix ends at block visible-1. Equal
FP32 values prefer the smaller ID. The selected IDs are returned in ascending
order with -1 padding. Each valid block expands to 16 request-logical tokens,
including all slots of the local block. Stage3 applies token-level visibility.

The select kernel reports an invalid visible length with lengths[row]=-1 and
a NaN among scanned dynamic candidates with lengths[row]=-2. Both cases
produce all -1 IDs. Short rows and all-forced rows do not read scores.
Callers requiring diagnostics can inspect the status before consuming a row.

The default launch distributes independent rows across available XCDs. Each
256-thread workgroup keeps one complete row's candidate pool, selection
threshold and sorting scratch on its own CU. A 1024-element input tile and
256-candidate compaction margin bound the pool to 1408 pairs. Radix selection
keeps all 32 score bits and resolves the threshold tie on the 16 bits of the
block ID. The final sort processes just the selected 128 IDs.

## Standalone build and test

From the repository root in the assigned DTK / PyTorch container:

```bash
export ROCM_HOME=/opt/dtk PYTORCH_ROCM_ARCH=gfx946 MAX_JOBS=1
export TORCH_EXTENSIONS_DIR="$PWD/.extensions"
# 130 container-local development headers and libunwind
export CPATH="$PWD/.deps/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$PWD/.deps/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
python3 -c 'from torch.utils.cpp_extension import load; load(name="msa2_stage2_local",sources=["csrc/gfx94/msa2/stage2/topk.cu"],extra_cuda_cflags=["-O3"],is_python_module=False,verbose=True)'
export MSA2_STAGE2_LIBRARY="$TORCH_EXTENSIONS_DIR/msa2_stage2_local/msa2_stage2_local.so"
export HIP_VISIBLE_DEVICES=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1
# Check host GPU usage and KFD processes before each run on a shared server.
flock -w 180 /tmp/lichaofan-msa2-gpu0.lock timeout 160 python3 -m pytest -q tests/msa2_test/{acc,func}/test_946_stage2*
flock -w 180 /tmp/lichaofan-msa2-gpu0.lock timeout 100 python3 tests/msa2_test/benchmark/test_946_stage2_prefill_fp32_benchmark.py --rows 128 --columns 4096 --repeat 100
```

The standalone test loader accepts MSA2_STAGE2_LIBRARY. After repository-wide
integration, omitting it loads the operators registered by msa.cuda.

## Validation on 130

Container working directory: /home/chaofanl/msa2-dev/msa2-stage2.
Build and test evidence: build-opt.log, pytest-final.log (14 passed, exit 0).
The runtime also printed a SharedSignalPool warning at shutdown. Earlier
versions of the test invocation aborted during runtime teardown after passing
the assertions (pytest-opt.log). Final tests move tensor setup/checks to the
CPU where practical and disable external pytest plugin autoload.

The unprofiled 128x4096 benchmark with 10 warmups and 100 repetitions measured
68.43 us for select and 8.83 us for expand (bench.log). Perf data for select
is in profile/2410_python3.12.perf, its collector log in profile.log and
the offline analysis in xcu.log:

```bash
/opt/dtk/XCompute-Light-4.13.4/bin/xcu stats -P profile/2410_python3.12.perf -S speed_of_light,occupancy,launch_statistics
```

Both XCDs appear in dispatch 4. XCU reports 13312 allocated LDS bytes,
60 VGPRs, zero spill and scratch for select. Code-object metadata reports
12904 declared LDS bytes and 57 VGPRs before allocation rounding. The
ISA in stage2.isa uses plain workgroup s_barrier, without try_wait/ebarrier.
With 128 workgroups, XCD0 achieved 4.49 active waves per CU versus a
theoretical 36. This small batch leaves room to compare per-row scheduling
at other row counts before choosing any explicit die mask.
