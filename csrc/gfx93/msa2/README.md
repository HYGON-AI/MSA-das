# MSA2 Stage1 Q8K8（gfx938）

`stage1/` 按 MSA v1 的组织拆分 host 入口、共享布局、压缩、prefill 和 decode。Prefill 依次尝试 BM256、128、64，每个 CTA 处理 16、8、4 个 query token 和一个页区间。每个 wave 以 MLS 搬入一页 32 个中心，同请求的四个 wave 共享 16 KiB LDS 中的 128 个中心。跨请求或不足一组时各 wave 单独加载。Prefill 和 Decode 共用 [MLS、DS 读取和局部归约](stage1/msa2_stage1_score.cuh)。

[Prefill Score](stage1/msa2_stage1_prefill_fp8_gfx938.cu) 在 BM256 完整四页路径中先做每个 lane 的局部最大值，四页 MMAC 完成后统一执行 DPP XOR 1 和 XOR 2。边界页逐页处理，保留逐行 Mask。

| 模式 | FP32 `k_scale` | Prefill MMAC 与规约 |
| --- | --- | --- |
| D128（默认） | `[physical_pages, 32]`，每个中心一个 | K 在前。先取同一中心的 4 个 head 最大值，再乘中心 scale，随后做 DPP、XOR 16 和 XOR 32 |
| D512 | `[physical_pages, 8]`，每个块一个 | Q 在前。先取同一 head 的 4 个中心最大值，用 DPP 规约 16 个 head，写回时乘块 scale |

Decode 和 Verify 两种模式都用 K 在前的 MMAC。D128 在中心间比较前缩放，D512 在写回前缩放。

Prefill 根据 `N = total_q × score_stride` 自动选择每 CU 的目标 CTA 总数。N ≤ 2¹⁹ 时取 4，2¹⁹ < N ≤ 2²⁰ 时取 8，2²⁰ < N < 2²³ 时取 16，N ≥ 2²³ 时取 32。可通过环境变量 `MSA2_PREFILL_CTAS_PER_CU` 指定正整数，调整后请重新捕获 Graph。详见[调度实现](stage1/msa2_stage1_block_max.cu)。

[Decode / Verify](stage1/msa2_stage1_decode_fp8_gfx938.cu) 令 `P = score_stride / 8`。平均每请求至少 4 行且 `total_q × P > 1024` 时，每组 4 行 Q。其余场景中，平均至少 2 行且 `total_q × P > 256` 时每组 2 行，剩余情况每组 1 行。同请求的行复用 K。内核用实时 offsets 确认请求边界，跨请求或末尾行数不足时逐行计算。

每个 Decode CTA 有 4 个 wave，各用 4 KiB 私有 LDS。令 `W = ceil(total_q / 每组行数) × P`，W 达到 2048、4096、8192 时，每 wave 的页数从 1 依次增加到 2、4、8。Q 常驻寄存器，当前 K 页读入寄存器后立即复用该槽预取下一页。

## 调用契约

**量化模式由调用方传入的 `k_scale` 形状决定。** 物理页为 `p`，逻辑块号为 `b`，块内中心为 `c`。默认 D128 用 `k_scale[p, (b % 8) * 4 + c]`，D512 用 `k_scale[p, b % 8]`。Compress 和 Score 使用同一组缓存。已有配套的 K8 与 scale 可直接复用。切换粒度时从原始 index K 重新压缩并重新捕获引用缓存的 Graph。Stage3 的独立标量保持不变。

从 `msa` 导入 `msa2_stage1_compress_fp8` 和 `msa2_stage1_block_max_fp8`。张量需在同一 gfx938 设备上连续存放。offsets、长度和页表为设备端 int32。Score 的 Q 和 K cache 基址需 8 字节对齐，普通 PyTorch 分配满足此要求。

- `msa2_stage1_compress_fp8(index_k, compress_query, cu_seqlens_k, past_lens, page_table, raw_tail, k_cache, k_scale, max_new_tokens=-1)` 接收 post-RoPE BF16 `index_k [total_new, 128]`、BF16 `compress_query [128]` 和请求尾块 BF16 `raw_tail [B, 16, 128]`。offsets 为 `[B+1]`，从 0 到 `total_new`，`past_lens [B]` 为追加前的 token 数。每请求 tail 的有效前缀有 `past_lens % 16` 行。内核分四个 4-token 窗口做 FP32 Softmax Pool，将中心舍入到 BF16，再按选定粒度量化为 E4M3FN。K cache `[physical_pages, 32, 128]` 和对应的 FP32 scale 原地更新，返回新的 BF16 尾块，末尾无效行内容未定义。`max_new_tokens` 可指定每请求本次追加量的上界，默认按输入形状和页表容量计算。
- `msa2_stage1_block_max_fp8(q, k_cache, k_scale, cu_seqlens_q, seq_lens, page_table, ...)` 接收 E4M3FN `q [Tq, 16, 128]`、上述缓存和每请求包含当前 query 的最终长度。返回 FP32 `score [Tq, round_up(ceil(max_kv_len/16), 32)]` 和 int32 `visible_blocks [Tq]`。`max_kv_len` 默认取页表容量，`is_prefill=False` 选择 decode/verify。底右 causal 对齐，每行跳过开头 `init_blocks` 个块、末尾 `local_blocks` 个可见块（含当前块）及不可见位置，统一写 `-inf`。默认 forced 配置为 `1/9`，`sm_scale` 默认 `1/sqrt(128)`。按照上表恢复缩放，在 16 个 head 和 4 个中心之间取最大值，最后乘 `sm_scale * log2(e)`。

`page_table [B, max_pages]` 每页对应 128 个原始 token。调用方为要访问的完整块预留有效物理页，保证追加写入的位置由本请求独占，并在同一 stream 或用 event 排序缓存读写。试探追加时保留已接受的原始 tail 及长度。若只接受了试探 chunk 的一部分，按接受的原始 K 重放追加以提交正确的尾块。Prefill 和 Decode 均整页读取含候选块的 K，仅完整且可排名的历史块产生有效分数。重新补满块时覆盖之前试探生成的中心。

当前入口面向模型归一化后的有限 Q、K 和训练得到的 probe，返回完整 FP32 score 面。调用方可按 query 窗口控制长序列的工作区。数值与性能验证分别进行，本版精度参照 Q8K8 的量化和 score 定义。
