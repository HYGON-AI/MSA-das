# MSA2 gfx938 测试

## 实卡选卡

运行正确性测试或性能测试前，可以用 `rocm-smi --showuse` 查看各卡的当前使用率。优先选空闲的 gfx938。如果都在使用，就选使用率最低的一张。比如编号为 3 的卡空闲，可在运行测试的终端设置 `HIP_VISIBLE_DEVICES=3`。

```bash
rocm-smi --showuse
export HIP_VISIBLE_DEVICES=3
```

只暴露这一张卡后，测试进程看到的编号是 `cuda:0`。性能脚本使用 `--device 0`。

## 正确性

从仓库根目录编译扩展后运行 gfx938 全套测试。

```bash
python setup.py build_ext --inplace
python -m pytest -q tests/msa2_test/938
```

测试在 gfx938 上运行。Stage1 用例使用独立的 CPU 池化、量化和打分参考，覆盖变长 prefill、decode/verify、逻辑页离散映射、跨块追加、试探尾块重算、零向量、极小 scale、FP8 舍入以及 causal/forced 屏蔽。找不到 gfx938 时会跳过 GPU 用例。

### 单独运行 Stage1

扩展编译后，从仓库根目录直接运行所需脚本。

```bash
python tests/msa2_test/938/test_msa2_stage1_prefill_fp8.py
python tests/msa2_test/938/test_msa2_stage1_decode_fp8.py
```

脚本会把 `-q`、`-k` 等选项传给 pytest。

### 单独运行 Stage2 / Expand

扩展编译后，从仓库根目录直接运行测试脚本。以下命令用合成 FP32 score 对照 CPU 参考，只执行 Top128 正确性用例。

```bash
python tests/msa2_test/938/test_msa2_stage2.py -q -k 'topk and not stage1_to'
```

省略 `-k` 可同时运行独立的 Expand 用例以及 Stage1 → Stage2 → Expand 联测。

### 单独运行 Stage3 Q8KV8

```bash
python tests/msa2_test/938/test_msa2_stage3_prefill_fp8.py -q
python tests/msa2_test/938/test_msa2_stage3_decode_fp8.py -q
```

Prefill 脚本覆盖单 split 的 paged/flat 和空 batch。Decode 脚本覆盖 decode/verify、1/2/4/8 split-KV、CUDA Graph 和 D192 combine。两个脚本都包含各自的 Stage1 → Stage2 → Stage3 联测。只跑 Stage3 单算子用例时可加 `-k 'not chain'`。

## 性能

按上面的[实卡选卡](#实卡选卡)步骤选择设备后，在仓库根目录运行性能脚本。两个脚本直接加载当前工作树的扩展。

```bash
python tests/msa2_test/938/benchmark_msa2_stage1_fp8.py \
    --suite framework --device 0 --csv /tmp/msa2_stage1_gfx938.csv

python tests/msa2_test/938/benchmark_msa2_stage1_fp8.py \
    --suite quick --device 0 --mode eager --flush-mib 512

python tests/msa2_test/938/benchmark_msa2_stage1_fp8.py --suite sweep --phase decode --dry-run
```

- `framework` 采用 [MSA128 FP8 prefill 的 9 组性能形状](../../msa_test/test_msa128_stage1_prefill_fp8_acc_bench.py)，包括 B=1/2/4/8、Q=1024、KV=147456 的长上下文组，并给 B=4 增加随机独立页和共享前缀。旧版 packed case 在 MSA2 使用连续分页。
- Decode/verify 参考 [MSA128 gfx938 短 Q 测试](../../msa_test/test_msa128_stage1_decode_bf16.py)，覆盖 Q=1、Q=8、B=4/8、147456 个历史 token、随机独立页和最多 131072 token 的共享前缀。另有单请求 4K decode 和跨块的 ragged verify。`sweep` 展开短 Q 的 4K 到 148480 KV 长度。
- 默认用 CUDA Graph 和 GPU event，分别测压缩追加、Score、两者串联。缓存历史在计时外用实际压缩算子生成，同一 case 的共享与独立页使用相同的逻辑数据。CSV 记录 p50/p90/min、追加补齐块数、score workspace、物理页数及计时参数。
- `QK TF/s` 按参与排名的块、16 个索引头、每块 4 个中心、D128 计算。短 Q 有些 case 本步只更新 BF16 尾部，对应 `completed_blocks=0`。`--flush-mib` 在 event 区间前清零指定大小的缓冲区。

### Stage3 Q8KV8 性能

```bash
python tests/msa2_test/938/benchmark_msa2_stage3_fp8.py \
    --phase both --kv-tokens 8192 --device 0 --csv /tmp/msa2_stage3.csv
```

`--phase prefill` 固定单 split。`--phase decode` 可用 `--splits 1 2 4 8` 比较调度档位。`--layout` 支持 paged 和 flat。脚本用预分配输出和 workspace，在 CUDA Graph 上用 GPU event 报告完整 Stage3 p50/p90。多 split 的完整时间包含 combine，另列 combine 单算子时间。
