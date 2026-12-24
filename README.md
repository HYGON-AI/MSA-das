# MSA-das

MSA-das 在海光 HCU 上实现 MiniMax Sparse Attention（MSA）和 MSA2。两条路径共用 Python 包 `msa` 和 PyTorch 扩展 `msa.cuda`。在 gfx938 上编译一次，即可运行两套算子。首次使用时，先按[编译](#编译)构建扩展，再按[快速验证](#快速验证)各运行一条测试命令。

| | MSA | MSA2 |
| --- | --- | --- |
| Stage1 打分 | BF16 或 FP8，按 128-token 页打分 | Q8K8，按 16-token 逻辑块打分 |
| Stage2 选择 | 每行每个索引头选 16 页 | 每行选最多 128 块，所有主 Q 头共享 |
| Stage3 输入 | 2048 个 token 索引，或 FP8 分页 Prefill / Verify8 专用布局 | 逻辑块 ID 和有效长度，直接读取 KV |
| 主 Attention | 64 个 Q 头，Q/K/V 均为 D128 | 128 个 Q 头，Q/K 为 D256，V 为 D192 |
| 数据类型 | BF16 支持 1 或 4 个 KV 头，FP8 E4M3FN 支持 4 个 KV 头，按张量缩放 | Q8KV8，K 和 V 共用一份 FP8 缓存 |

[CI 测试](#ci-测试) · [正确性测试](#正确性测试) · [性能测试](#性能测试) · [MSA 调用](#msa-调用) · [MSA2 调用](#msa2-调用) · [源码目录](#源码目录)

## 编译

以下命令均在仓库根目录运行，以 **gfx938** 为例。使用 Linux、海光 DTK、带 HIP 支持的 PyTorch 和支持 C++20 的宿主编译器。确保 `aicc` 在 `PATH` 中。已验证的环境为 Python 3.10、DTK 26.04.1、PyTorch 2.11.0 和 HIP 6.3。

- 如果找不到 DTK，请将 `ROCM_HOME` 设为 DTK 安装目录。构建使用 `setuptools`，建议安装 `ninja` 加速编译。打包需要 `wheel`。
- MSA2 使用 `pytest`。完整的 MSA 测试需要 NumPy、Rich 和与当前环境匹配的 Triton。可按需运行 `python3 -m pip install setuptools ninja wheel pytest numpy rich` 补齐通用依赖。

```bash
command -v aicc
python3 -c 'import torch; print(torch.__version__, torch.version.hip)'
git submodule update --init -- csrc/hytlass
export MSA_BUILD_ARCHS=gfx938
export MAX_JOBS=8
bash build_inplace.sh
```

`torch.version.hip` 应有版本号。构建成功后脚本会打印当前仓库下的 `msa/cuda*.so` 路径。默认使用 `python3`，可用 `PYTHON` 指定其他解释器，运行测试时也要使用同一解释器。

<details>
<summary>离线构建、重新编译和安装 wheel</summary>

- 离线时可用 `export MSA_HYTLASS_DIR=/path/to/hytlass` 代替子模块初始化。该目录应对应 [HYTLASS 0.2.0](https://github.com/HYGON-AI/hytlass/tree/e34ce4433f58f2b814ab03d0c15a91b0fd8b3a3d)，包含 `include/hytlass/hytlass.h` 和 `include/hute/tensor.hpp`。
- `MSA_BUILD_ARCHS` 默认是 `gfx938,gfx936,gfx928`。只在 gfx938 上使用时可按上文指定单一目标。`MAX_JOBS` 控制编译并行度，内存不足时可调小。
- 修改源文件后可重新运行 `bash build_inplace.sh`。改动公共头文件、切换目标架构或遇到旧构建缓存时，使用 `FULL=1 bash build_inplace.sh` 清空 `build/` 后重编。构建过程会生成 `msa/version.py` 和 HIP 文件。
- 需要分发时使用 [build_wheel.sh](build_wheel.sh)。脚本会清理 `build/`、`msa.egg-info/` 和 `dist/msa-*.whl`，再生成新 wheel。

```bash
MSA_BUILD_ARCHS=gfx938 bash build_wheel.sh
python3 -m pip install --no-deps dist/msa-*.whl
```

wheel 版本后缀为 `msa.opt<MSA_BUILD_OPT>.dtk<DTK版本>`，构建标签默认为 `0`，可用 `MSA_LOCAL_VERSION` 追加本地版本信息。安装环境须已有匹配的 HIP PyTorch。验证安装包时请在仓库外运行，确保 `PYTHONPATH` 未指向源码目录。可用 `python3 -c 'import msa.cuda; print(msa.cuda.__file__)'` 确认实际加载位置。

</details>

## 快速验证

### 实卡选卡

用 `rocm-smi` 查看利用率。假设物理卡 3 空闲，在同一个终端设置下列环境变量。只暴露一张卡后，进程内使用 `cuda:0`，性能脚本传 `--device 0`。

```bash
rocm-smi --showuse
export HIP_VISIBLE_DEVICES=3  # 替换成空闲卡编号
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import torch, msa.cuda; print(torch.cuda.get_device_properties(0).gcnArchName, msa.cuda.__file__)'
```

### 运行快速测试

确认设备架构以 `gfx938` 开头，扩展来自当前仓库。后续测试和 Python 示例沿用同一终端的环境变量。

```bash
# MSA：检查 BF16 / FP8 的 Prefill、Decode 和 Verify 分派及数值
python3 tests/msa_test/test_msa128_stage1_dispatch.py

# MSA2：从索引 K 压缩到主 Attention，覆盖 Prefill 和 Decode
python3 -m pytest -q -rs tests/msa2_test/938 -k stage1_stage2_stage3_chain
```

MSA 脚本通过时打印 `ALL PASSED`，MSA2 应显示 `3 passed`。如果只看到 `SKIP` 或 `skipped`，请检查设备架构和可见卡设置。`-q` 精简输出，`-rs` 显示跳过原因，`-k` 按用例名筛选。

## CI 测试

[ci_test/](ci_test/) 提供独立的精度和性能入口，默认依次执行 MSA、MSA2。请先[选择空闲的 gfx938](#实卡选卡)。测试原地编译的扩展时沿用上面的 `PYTHONPATH`。测试 wheel 时，在安装了待测包及测试依赖的环境中运行，并确保 `PYTHONPATH` 没有指向源码仓库。入口会打印实际加载的扩展路径，设备不匹配或测试失败时返回非零退出码。

```bash
python3 ci_test/run_accuracy.py
python3 ci_test/run_performance.py

# 查看清单、只跑一个版本或指定脚本
python3 ci_test/run_accuracy.py --list
python3 ci_test/run_accuracy.py --suite msa
python3 ci_test/run_performance.py --suite msa2
python3 ci_test/run_accuracy.py --only test_msa2_stage2.py
```

两个入口都支持 `--list`、`--suite msa|msa2|all` 和 `--only 文件名`。性能 CSV 默认保存在当前目录的 `out/ci_test/msa/` 和 `out/ci_test/msa2/`，可用 `--output-dir` 指定其他输出目录。部分 MSA 性能脚本会先做精度校验。MSA2 使用 D128，Stage2 分别测 Prefill 和 Decode，Stage3 使用真实选块和自动分片。性能回退阈值由 CI 按同一设备和输入形状的基线配置。

`ci_test/` 包含测试脚本和公共依赖的独立副本。更新 `tests/` 中的相关脚本或依赖时，请同步更新 `ci_test/` 中的副本。单独交付时用以下命令打包，解压后可在包含 `ci_test/` 的目录运行上述命令。

```bash
mkdir -p out
zip -qr out/ci_test_gfx938.zip ci_test LICENSE -i '*.py' LICENSE
```

## 正确性测试

### MSA

[MSA 测试目录](tests/msa_test/) 里的脚本可单独运行。Stage1 见[快速测试](#运行快速测试)。以下命令验证 Stage2 选页和动态边界、Expand 以及 Stage3 的 FP8 Prefill Graph 回放。

```bash
python3 tests/msa_test/test_msa128_stage2.py
python3 tests/msa_test/test_msa128_live_topk.py
python3 tests/msa_test/test_msa128_expand.py
python3 tests/msa_test/test_msa128_fp8_prefill_graph.py
python3 tests/msa_test/test_msa128_paged_prefill.py
python3 tests/msa_test/test_msa128_verify.py
```

Stage3 回归入口执行 Prefill、Decode、Split-KV 和分块 Prefill 四个脚本。`--fail-fast` 表示首次失败即停止。

```bash
python3 tests/msa_test/run_msa128_correctness.py --fail-fast
```

要查看或运行全部 MSA 测试脚本，可使用以下命令。第一条只列出脚本。第二条将日志和 JUnit 报告写入 `out/msa_ci/`。`MSA128_CORRECTNESS_ONLY=1` 会跳过支持该变量的性能段，独立性能脚本仍会执行。

```bash
python3 tests/msa_test/run_msa_ci.py --dry-run
MSA128_CORRECTNESS_ONLY=1 python3 tests/msa_test/run_msa_ci.py --junit out/msa_ci/msa_ci.xml
```

### MSA2

运行 [gfx938 全套测试](tests/msa2_test/938/)，或按阶段选择下面任意一条命令。

```bash
python3 -m pytest -q -rs tests/msa2_test/938

python3 tests/msa2_test/938/test_msa2_stage1_prefill_fp8.py -q
python3 tests/msa2_test/938/test_msa2_stage1_decode_fp8.py -q
python3 tests/msa2_test/938/test_msa2_stage2.py -q
python3 tests/msa2_test/938/test_msa2_stage3_prefill_fp8.py -q
python3 tests/msa2_test/938/test_msa2_stage3_decode_fp8.py -q
```

Stage1 覆盖 D128 和 D512 两种量化粒度，跨阶段联测默认用 D128。Stage2 默认包含 Top128、Expand 和上游联测。只测 Top128 时追加 `-k 'topk and not stage1_to'`。Stage3 脚本默认包含三阶段联测，只测 Stage3 时追加 `-k 'not chain'`。

## 性能测试

**MSA Stage2** 的[独立测试](tests/msa_test/benchmark_msa128_stage2.py)用 GPU Event 测量 Graph 中的 Top16，输出 p50、p90 和临时空间。默认使用 BF16 Stage1 的分数，造数和打分不计时。`--source` 还可选 `stage1-fp8`、`random`、`ties` 和 `equal`。用 `--suite all` 加测大容量短上下文和 Q=128/129 边界。

```bash
python3 tests/msa_test/benchmark_msa128_stage2.py --suite quick --k-end both --output both \
    --csv out/msa_stage2/quick.csv
```

**MSA** 的 FP8 Stage3 脚本先检查正确性，再测性能。只检查正确性时，在命令前加 `MSA128_CORRECTNESS_ONLY=1`。

```bash
python3 tests/msa_test/test_msa128_fp8_prefill.py
python3 tests/msa_test/test_msa128_fp8_decode.py
```

**MSA2** 的脚本默认使用 Graph 回放和 GPU Event 计时。`--kv-tokens` 表示每个请求追加本轮 Q 后的总 KV 长度。以下命令分别测量三个阶段。

```bash
python3 tests/msa2_test/938/benchmark_msa2_stage1_fp8.py --suite quick --device 0
python3 tests/msa2_test/938/benchmark_msa2_stage2.py \
    --batch 4 --q-len 1 --kv-tokens 16384 --include-score
python3 tests/msa2_test/938/benchmark_msa2_stage3_fp8.py \
    --phase both --indices stage2 --scale-dim 128 --splits 0
```

| 脚本 | 计时范围和常用参数 |
| --- | --- |
| Stage1 | 分别测压缩、打分及两者串联。`--suite framework` 覆盖常见形状，`--suite sweep --dry-run` 可查看扫描列表。 |
| Stage2 | 默认用 Stage1 生成的分数测 Exact Top128。`--include-score` 另外测打分和 Top128 串联，不含压缩。 |
| Stage3 | `--indices stage2` 在计时前运行 Stage1 和 Stage2。计时只包含 Attention 和需要时的 Combine。Prefill 固定单片，Decode 可用 `--splits 0 1 2 4 8 16` 对比自动和手动分片。 |

三个 MSA2 性能脚本均支持 `--help` 和 `--csv 文件路径`。Stage1、Stage2 默认用 D128。Stage3 脚本默认用合成索引，使用真实选块时默认 D512，示例显式指定 D128。

## MSA 调用

1. `msa128_stage1_page_max` 返回每页可见 token 的最大 QK 点积，尚未乘 Softmax 缩放系数。`is_prefill`、`is_decode`、`is_verify` 必须恰有一个为真。
2. `msa128_stage2_topk_select` 按页号升序返回 16 个逻辑页 ID，不足处填 `-1`。
3. `msa128_expand_block_indexes` 处理因果掩码、有效长度和页表映射，生成 Stage3 所需的 token 索引。
4. Prefill 调用 `flash_mla_sparse_fwd`，返回 BF16 输出、FP32 最大 logits 和 LSE。Decode 调用 `flash_mla_with_kvcache`，通过 `get_mla_metadata()` 获取调度元数据，返回 BF16 输出和形状为 `[B, H, Q]` 的 FP32 LSE。

<details>
<summary>运行 MSA 的 BF16 Prefill 示例</summary>

单请求使用 4 个索引 Q 头选页，供主 Attention 的 4 个 KV 头使用。Q 对应 4096 个 KV token 的最后 32 个位置。

```python
import torch
import msa

def bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

q_len, kv_len = 32, 4096
scores = msa.msa128_stage1_page_max(bf16(q_len, 4, 128), bf16(kv_len, 1, 128))
pages = msa.msa128_stage2_topk_select(scores, num_valid_pages=kv_len // 128)
tokens = msa.msa128_expand_block_indexes(
    pages, qo_offset=kv_len - q_len, seqused_k=kv_len
)
out, max_logits, lse = msa.flash_mla_sparse_fwd(
    bf16(q_len, 64, 128), bf16(kv_len, 4, 128), tokens,
    sm_scale=128**-0.5, v=bf16(kv_len, 4, 128)
)
print(out.shape, out.dtype)  # [32, 64, 128], torch.bfloat16
```

</details>

### gfx938 上的 FP8 分页 Prefill 与 Verify8

以下接口可通过 `msa` 或 `msa.cuda` 调用，使用同一设备上的 E4M3FN 数据、连续 int32 元数据和单元素 FP32 缩放张量。每页 128 个 token，每个 KV 头选 16 页。不满足下列条件时继续用上面的通用接口。

- `msa128_paged_prefill(q, k, v, selected, k_end, cu_q, page_table, sm_scale, q_scale, k_scale, v_scale, p_scale)` 直接读逻辑页，返回 BF16 输出。Q 为 `[R,64,128]`，K/V 为 `[128*N,4,128]`，最后一维连续。选页结果 `[R,4,16]` 用 -1 补齐，`k_end[R]` 是每行可见 token 数。`cu_q[S+1]` 是从 0 到 R 的分段前缀和，`page_table[S,P]` 将每段逻辑页映射到物理页。示例见[分页对照测试](tests/msa_test/test_msa128_paged_prefill.py)。
- `Verify8PageSelector(ends, page_ids, scale, pages_per_request)` 用于 B 个请求，每个请求 8 个查询，B 为 1 到 32，页容量 P 为 1 到 2048。构造时传入每行可见长度 `ends[8*B]` 和扁平物理页表 `page_ids[B*P]`。在图捕获前构造，回放前可原地更新输入。`select(query, cache)` 接受连续的索引 Q `[8*B,4,128]` 和 K `[N,1,128,128]`。`select_scores(scores)` 接受 FP32 分数 `[4,ceil(P/128)*128,8*B]`。两个方法复用同一输出 `[8*B,4,16]`，需要保留结果时调用 `clone()`，不同并发流各用一个实例。短行可包含超出可见长度的填充页，生成描述符时须按 ends 裁剪。
- `msa128_verify8_spans_int8(q, k, v, spans, scale, p_scale=None)` 接受连续的 Q `[B,8,64,128]`、K/V `[N,128,4,128]` 和描述符 `[B,8,4,64]`。每页四个整数 `(history_base, history_len, suffix_base, valid_len)`，满足 `0 <= history_len <= valid_len <= 128`。页内偏移 i 在历史段时读取物理 token `history_base+i`，在后缀段时读取 `suffix_base+i`。空页可写为 `(-1,0,0,0)`。调用方负责生成有效描述符，不能直接传选页结果。返回与 Q 同形状的 INT8 输出和 `[8*B,1]` 的逐 token FP32 尺度。示例见[历史与后缀边界测试](tests/msa_test/test_msa128_verify.py)。

#### Verify8 的输入限制

| 入口 | 批量与页数 | 存储约束 |
| --- | --- | --- |
| `Verify8PageSelector.select` | 请求数 B 为 1–32，每请求逻辑页容量 P 为 1–2048，索引缓存物理页数为 1–2³¹−1 | query、cache 连续，起始地址均按 128 字节对齐。被访问的 page_ids 必须落在索引缓存内 |
| `Verify8PageSelector.select_scores` | 与构造时的 B、P 一致，页维向上补齐到 128 的整数倍 | FP32 连续张量。最后可见页优先，其他页的正无穷按最大有限值处理，NaN 按负无穷处理 |
| `msa128_verify8_spans_int8` | 请求数 B 为 1–32767，主 KV 物理池页数 N 为 1–8192 | Q、K、V 和 spans 均连续。Q/K/V 起始地址按 128 字节对齐，spans 按 16 字节对齐 |

连续切片可能因非零存储偏移而不满足对齐要求。可以用 `clone()` 重新分配。超过批量或页数限制时，调用方应选择通用选页及 `flash_mla_with_kvcache` 路径。

在 `msa128_verify8_spans_int8` 中，`scale` 是 Q、K、V 共享的反量化尺度。可选的 `p_scale` 是归一化前的 softmax 权重转成 FP8 时的乘数，省略时为 1。两者均应是同设备上只含一个正有限值的连续 FP32 张量。使用很小的 Q/K/V 尺度时，请保留默认的概率尺度，避免权重全部舍入为零。要复现原先的共用尺度行为，可显式传入 `p_scale=scale`。

## MSA2 调用

1. `msa2_stage1_compress_fp8` 将 BF16 索引 K 每 16 个 token 池化成 4 个中心，量化并写入分页 FP8 缓存，返回下次追加使用的尾块。`msa2_stage1_block_max_fp8` 用 16 个索引 Q 头生成 FP32 `score` 和 int32 `visible_blocks`。Decode 和 Verify 传 `is_prefill=False`。
2. `msa2_stage2_topk_select` 直接消费这两项输出。默认强制保留首块和最近 9 个可见块，其余按分数从高到低选取，同分优先较小的块 ID。返回升序逻辑块 ID `[R, 128]` 和有效长度 `[R]`，不足处填 `-1`，`R` 为各请求的 Q 行数之和。
3. `msa2_stage3_attention_fp8` 直接读取逻辑块 ID 和长度。V 使用共享 KV 的后 192 维。默认 `num_splits=0` 自动选择分片，指定 `1/2/4/8/16` 可手动覆盖。返回 BF16 输出 `[R, 128, 192]` 和可选 FP32 LSE `[R, 128]`。仅在需要物理 token 索引时调用 `msa2_expand_block_indexes`。

<details>
<summary>运行 MSA2 的 Q8KV8 Prefill 示例</summary>

示例从空缓存一次写入 4096 个索引 K，查询末尾 32 个位置。索引缓存与主 KV 使用相同的连续页号，主分支的 Q、K、V scale 均取 1。

```python
import torch
import msa

def bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

def i32(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)

q_len, kv_len = 32, 4096
n_pages = kv_len // 128
pages = torch.arange(n_pages, device="cuda", dtype=torch.int32)[None, :]
cu_q, seq = i32([0, q_len]), i32([kv_len])
fp8 = torch.float8_e4m3fn
centers = torch.empty(n_pages, 32, 128, device="cuda", dtype=fp8)
scales = torch.empty(n_pages, 32, device="cuda", dtype=torch.float32)
tail = torch.zeros(1, 16, 128, device="cuda", dtype=torch.bfloat16)
tail = msa.msa2_stage1_compress_fp8(
    bf16(kv_len, 128), bf16(128), i32([0, kv_len]), i32([0]),
    pages, tail, centers, scales
)
scores, visible = msa.msa2_stage1_block_max_fp8(
    bf16(q_len, 16, 128).to(fp8), centers, scales, cu_q, seq, pages
)
ids, lengths = msa.msa2_stage2_topk_select(scores, visible)
one = torch.ones(1, device="cuda", dtype=torch.float32)
out, lse = msa.msa2_stage3_attention_fp8(
    bf16(q_len, 128, 256).to(fp8), bf16(n_pages, 128, 256).to(fp8),
    ids, lengths, cu_q, seq, one, one, one, page_table=pages, return_lse=True
)
print(out.shape, out.dtype)  # [32, 128, 192], torch.bfloat16
```

</details>

<details>
<summary>MSA2 缓存、量化和分片参数</summary>

- 索引 K 和主 KV 每个物理页均对应 128 个原始 token。索引 K 缓存为 `[P, 32, 128]`，`P` 是物理页数。连续 FP32 `k_scale` 的形状决定量化粒度。`[P, 32]` 表示每中心一个 scale（D128），`[P, 8]` 表示每块一个 scale（D512）。切换粒度时需重新压缩并重新捕获 Graph。
- 示例中的张量在同一设备上连续存放。累计偏移、长度和页表为 int32。`cu_seqlens_k` 和 `cu_seqlens_q` 分别表示本轮追加的 K 和查询 Q 的累计偏移。`past_lens` 是追加前的 KV 长度，`seq_lens` 是追加后的长度。索引 K 与主 KV 可以使用不同的页表。
- 压缩时传入旋转位置编码后的 BF16 `index_k [total_new, 128]` 和池化权重 `compress_query [128]`。每 4 个 token 做一次 Softmax 池化。缓存原地更新，`raw_tail [B, 16, 128]` 每行只使用前 `past_lens % 16` 个 token。试探追加若只接受部分 token，需用原始尾块和已接受的 K 重新执行追加。
- 打分时传入 FP8 E4M3FN `q [R, 16, 128]`。`score` 的列数是 `ceil(max_kv_len / 16)` 向上对齐到 32，默认按页表容量计算。不可见块和强制保留块的分数均为 `-inf`。自定义 `init_blocks` 和 `local_blocks` 时，Stage1 与 Stage2 必须使用相同的值。
- Stage3 传入分页 KV `[P, 128, 256]` 和 `page_table`，或连续 KV `[Tkv, 1, 256]` 和 `kv_indptr`。两种寻址方式选其一。`q_scale`、`k_scale`、`v_scale` 各为单元素 FP32 张量。
- 自动分片按主 KV 容量和总查询行数 `R` 选择。平均每请求超过 16 行 Q 时使用单片。短 Q 且 `R=1` 或 `R=2` 时，KV 容量超过 1024 个 token 会自动使用 16 片。例如 B1/Q1、B2/Q1 和 B1/Q2 都能触发。KV 容量按主缓存布局估算，实际有效长度仍由设备端读取。
- 对满 Top128 的短 Q，`R=3～7` 用 8 片，`R=8～31` 用 4 片（`R=18` 用 2 片），`R=32～36` 用 2 片，`R≥37` 用单片。不同档位的 P8 量化舍入可能不同。
- 预分配时用 `msa2_stage3_num_splits(R, B, kv_tokens)` 查询实际分片数 `S`。分页时传 `page_table.size(1) * 128` 作为容量，连续布局且 `B > 0` 时传 `kv.size(0) // B`。`S > 1` 时可提供 FP32 `partial_o [R, S, 128, 192]` 和 `partial_lse [R, S, 128]`。从 8 片切到 16 片时，每行工作区从 772 KiB 增至 1544 KiB，需按新 `S` 分配并重新捕获 Graph。独立合并入口是 `msa2_stage3_combine_fp8`。
- 需要采集 Stage1 指令时，可在已配置 xprof 的环境中运行 `bash run_stage1_perf_xprof.sh prefill 1 2048 16384 128`。末尾参数为量化粒度，默认结果目录为 `out/stage1/`。

</details>

## 源码目录

| 内容 | MSA | MSA2 |
| --- | --- | --- |
| Stage1 | [Page Max](csrc/gfx93/msa/stage1/) | [压缩与调度](csrc/gfx93/msa2/stage1/common/) · [Prefill](csrc/gfx93/msa2/stage1/prefill/) · [Decode](csrc/gfx93/msa2/stage1/decode/) |
| Stage2 | [Top16 与 Expand](csrc/gfx93/msa/stage2/) | [Exact Top128 与 Expand](csrc/gfx93/msa2/stage2/) |
| Stage3 | [Prefill 与 Decode](csrc/gfx93/msa/stage3/) | [接口与公共算子](csrc/gfx93/msa2/stage3/common/) · [Prefill](csrc/gfx93/msa2/stage3/prefill/) · [Decode 与 Combine](csrc/gfx93/msa2/stage3/decode/) |

MSA2 Stage3 的 Prefill 和 Decode 共用 Python 入口，各自编译独立的 Attention 内核。平均每请求 Q 不超过 16 行或指定多片时走 Decode，多片结果由 Combine 合并。其余单片请求走 Prefill。当总行数超过 CU 数的两倍、分页 KV 的页跨度为 32 KiB 且 Q 和 KV 均为 16 字节对齐时，自动使用长 Prefill 专用内核。它支持单请求和变长多请求，其他布局沿用通用路径。

Python 导出见 [msa/__init__.py](msa/__init__.py)。MSA 的 [索引接口](msa/msa_interface.py) 与 [Attention 接口](msa/stage3_interface.py) 提供参数说明。MSA2 的绑定见 [api.cpp](csrc/api/api.cpp)，完整的 Prefill 和 Decode 联测见 [Stage3 参考实现](tests/msa2_test/938/stage3_fp8_reference.py)。

<details>
<summary>gfx938 内核选择</summary>

| 环境变量 | 可选值 | 默认值 |
| --- | --- | --- |
| `MSA_STAGE1_KERNEL`（BF16 Prefill） | `v10`、`v6`、`v6_64`、`v6_pair` | `v10` |
| `MSA_STAGE1_KERNEL`（BF16 Decode / Verify） | `v7`、`v8`、`v9` | `v8` |
| `MSA_STAGE1_FP8_KERNEL`（Prefill） | `v1`、`v2`、`v4`、`v6`、`v7`、`v8`、`v9`、`v10`，v7 至 v10 还支持 `prof` 后缀 | `v8` |
| `MSA_STAGE1_FP8_PAGES`（v8 至 v10） | `4`、`8`、`16`、`32` | 自动 |
| `MSA_STAGE1_DECODE_FP8_KERNEL` | `v1` | `v1` |
| `MSA128_FP8_PREFILL_KERNEL` | `v1`、`v2` | `v2` |
| `MSA128_FP8_PREFILL_SLOTS`（Stage3 v2） | `2` | `2` |
| `FLASH_MLA_BF16_MSA_FORCE_SPLITS`（MSA Stage3 Decode） | 64∶1 仅 `1`。64∶4 的 BF16 支持 `1/2/4/8/16/32`，FP8 支持 `1/2/4/8/16` | 自动 |
| `MSA2_PREFILL_CTAS_PER_CU`（MSA2 Stage1） | 正整数，调整后需重新捕获 Graph | 按输入形状选择 |

**MSA2 Stage1 的调度与量化**

- [Prefill 调度](csrc/gfx93/msa2/stage1/common/msa2_stage1_block_max.cu) 依次尝试 BM256、128、64，分别处理 16、8、4 行 Q。同一请求的 4 个 wave 可共享 16 KiB LDS 中的 128 个中心。设 `N = R × score_stride`，其中 `score_stride` 为每行分数的列数。N ≤ 2¹⁹ 时每 CU 目标为 4 个 CTA，2¹⁹ < N ≤ 2²⁰ 时为 8，2²⁰ < N < 2²³ 时为 16，N ≥ 2²³ 时为 32。
- [Decode / Verify](csrc/gfx93/msa2/stage1/decode/msa2_stage1_decode_fp8_gfx938.cu) 按请求内的行数复用 K。令 `P = score_stride / 8`。平均每请求至少 4 行且 `R × P > 1024` 时每组 4 行，否则平均至少 2 行且 `R × P > 256` 时每组 2 行，其余逐行处理。每个 CTA 有 4 个 wave，各用 4 KiB LDS，在计算当前页时预取下一页。
- [打分原语](csrc/gfx93/msa2/stage1/common/msa2_stage1_score.cuh) 在 D128 模式下先按每个中心的 scale 恢复分数，再比较不同中心。D512 模式在块内取最大值后乘块 scale。Prefill 的 D128 与 D512 分别以 K 和 Q 作为 MMAC 的第一个输入，Decode 两种模式均以 K 在前。

</details>

## 上游与许可

MSA-das 基于 [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA) 的 `main` 分支，参考提交为 [80434d7f67877c6570ca19cac444b84bc9855dac](https://github.com/MiniMax-AI/MSA/commit/80434d7f67877c6570ca19cac444b84bc9855dac)，由 Hygon Information Technology Co., Ltd. 修改。项目采用 [MIT 许可证](LICENSE)。HYTLASS 的来源和许可见[第三方声明](THIRD_PARTY_NOTICES.md)。
