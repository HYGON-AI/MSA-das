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

Stage1 默认使用 D128。两种模式的 K 缓存均为 FP8 `[physical_pages, 32, 128]`。调用方传入的连续 FP32 `k_scale` 决定粒度，`[physical_pages, 32]` 表示每中心一个 scale，`[physical_pages, 8]` 表示每四个中心一个 scale（D512）。正确性测试覆盖两种模式，跨阶段联测默认使用 D128。切换模式时须重新压缩 K 并重新捕获 Graph。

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

省略 `-k` 可同时运行独立的 Expand 用例以及 Stage1 → Stage2 → Expand 联测。Top128 用例覆盖单 CTA 和长行分段、跨段同分、FP32 相邻值、无效行、输出保护区和 Graph 重放时可见长度的变化。

### 单独运行 Stage3 Q8KV8

```bash
python tests/msa2_test/938/test_msa2_stage3_prefill_fp8.py -q
python tests/msa2_test/938/test_msa2_stage3_decode_fp8.py -q
```

Prefill 脚本覆盖单 split 的 paged/flat 和空 batch。Decode 脚本覆盖自动调度、手动 1/2/4/8 split-KV、短 KV、预分配、Graph 重放和 D192 combine。两个脚本都包含各自的 Stage1 → Stage2 → Stage3 联测。只跑 Stage3 单算子用例时可加 `-k 'not chain'`。

## 性能

按上面的[实卡选卡](#实卡选卡)步骤选择设备后，在仓库根目录运行性能脚本。脚本直接加载当前工作树的扩展。

### Stage1 Q8K8 性能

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

### Stage1 量化粒度与 xprof

性能脚本和单次采集脚本默认用 D128，传 `--scale-dim 512` 可切换到 D512。CSV 的 `scale_dim` 列记录粒度。仓库根目录的 xprof 脚本将第 5 个位置参数作为粒度，输出文件名带有 `d128` 或 `d512`。每次执行仅发起一次目标 kernel，xprof 会自行回放采集计数器。

```bash
python tests/msa2_test/938/benchmark_msa2_stage1_fp8.py --phase prefill --scale-dim 512
./run_stage1_perf_xprof.sh prefill 1 2048 16384
./run_stage1_perf_xprof.sh prefill 1 2048 16384 512
```

### Stage2 Exact Top128 性能

```bash
python tests/msa2_test/938/benchmark_msa2_stage2.py \
    --phase decode --batch 4 --q-len 1 --kv-tokens 147456 --scale-dim 512 --include-score
python tests/msa2_test/938/benchmark_msa2_stage2.py \
    --phase prefill --batch 1 --q-len 1048 --kv-tokens 16384
python tests/msa2_test/938/benchmark_msa2_stage2.py \
    --source ascending --batch 1 --q-len 1 --kv-tokens 1048576
```

- 默认 `--source stage1` 在计时前用合成输入执行真实的 Stage1 压缩和打分，默认粒度为 D128。可改用 `random`、`ascending`、`equal` 或 `ties` 直接构造 FP32 分数。所有模式按每行的位置计算可见块数，使用默认 forced 配置 1/9。
- `topk` 用预分配输出统计一次完整选择，含长行的分段与合并。传 `--include-score` 另测打分与 Top128 串联，不含压缩、Expand 或主 attention。仅 `stage1` 数据源支持该选项。
- 使用 Graph 和 GPU event，报告每次调用的 p50/p90。可设置 `--warmup`、`--samples`、`--calls-per-replay`。仅显式指定 `--csv 文件路径` 时写出 CSV。

### Stage3 Q8KV8 性能

```bash
python tests/msa2_test/938/benchmark_msa2_stage3_fp8.py \
    --phase both --kv-tokens 8192 --device 0 --csv /tmp/msa2_stage3.csv

python tests/msa2_test/938/benchmark_msa2_stage3_fp8.py \
    --phase decode --batch 4 --decode-q 8 --kv-tokens 16384 \
    --layout paged --indices stage2 --scale-dim 128 --splits 0 1 2 4 8
```

- `--phase prefill` 固定单片。`--phase decode` 默认比较自动和手动四档，`--decode-q` 是每请求的 query 数，`--splits 0` 仅测自动。控制台的 `requested` 和 `S` 分别对应 CSV 的 `requested_splits` 和 `splits`。前者为传入值，后者为实际选择。
- `--indices stage2` 在计时前用 Stage1 和 Stage2 选块，`--scale-dim 128` 指定 D128，省略时沿用此脚本原有的 D512。默认 `--indices spread` 用合成的分散索引。`--layout` 支持 paged 和 flat。预分配输出和 workspace 后在 Graph 上用 GPU event 报告完整 Stage3 p50/p90，多片包含 combine，另列 combine 单算子时间。
- `msa2_stage3_attention_fp8` 的 `num_splits` 默认为 0。在 gfx938 上，平均每请求 Q ≤ 16 且填满 Top128 时，拼接总行数 R 为 1～11、12～44、45～56、≥57 时依次用 8、4、2、1 片。短 KV 还会限制分片。平均 Q > 16 固定单片。可显式传入 1、2、4、8，若需要复现之前的单片 P8 舍入，传 1。
- 预分配时先调用 `msa.msa2_stage3_num_splits(R, B, kv_tokens)`。Paged 用 `page_table.size(1) * 128`，flat 非空批次用 `kv.size(0) // B`。若实际 S > 1，传连续 FP32 `partial_o [R,S,128,192]` 与 `partial_lse [R,S,128]`，否则省略这两个参数。调度不读取 GPU 上的有效长度，页表预留较大时可显式选档。
