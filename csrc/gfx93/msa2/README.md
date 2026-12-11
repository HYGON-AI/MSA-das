# MSA2 Stage1 Q8K8（gfx938）

`stage1/` 按 MSA v1 的组织拆分 host 入口、共享布局、压缩、prefill 和 decode。Prefill 一个 CTA 处理四行 query，同请求的行共享单槽 LDS 里的 K tile。跨请求时各 wave 独立加载。Decode 把同一 query 的 K tiles 分给四个 wave。两条路使用同一个 gfx938 FP8 MMAC 和 FP32 MaxMax 归约。

## 调用契约

从 `msa` 导入 `msa2_stage1_compress_fp8` 和 `msa2_stage1_block_max_fp8`。张量需在同一 gfx938 设备上连续存放。offsets、长度和页表为设备端 int32。Score 的 Q 和 K cache 基址需 8 字节对齐，普通 PyTorch 分配满足此要求。

- `msa2_stage1_compress_fp8(index_k, compress_query, cu_seqlens_k, past_lens, page_table, raw_tail, k_cache, k_scale, max_new_tokens=-1)` 接收 post-RoPE BF16 `index_k [total_new, 128]`、BF16 `compress_query [128]` 和请求尾块 BF16 `raw_tail [B, 16, 128]`。offsets 为 `[B+1]`，从 0 到 `total_new`，`past_lens [B]` 为追加前的 token 数。每请求 tail 的有效前缀有 `past_lens % 16` 行。内核分四个 4-token 窗口做 FP32 Softmax Pool，将中心舍入到 BF16，再按中心量化为 E4M3FN。K cache `[physical_pages, 32, 128]` 和 FP32 scale `[physical_pages, 32]` 原地更新，返回新的 BF16 尾块，末尾无效行内容未定义。`max_new_tokens` 可指定每请求本次追加量的上界，默认按输入形状和页表容量计算。
- `msa2_stage1_block_max_fp8(q, k_cache, k_scale, cu_seqlens_q, seq_lens, page_table, ...)` 接收 E4M3FN `q [Tq, 16, 128]`、上述缓存和每请求包含当前 query 的最终长度。返回 FP32 `score [Tq, round_up(ceil(max_kv_len/16), 32)]` 和 int32 `visible_blocks [Tq]`。`max_kv_len` 默认取页表容量，`is_prefill=False` 选择 decode/verify。底右 causal 对齐，每行跳过开头 `init_blocks` 个块、末尾 `local_blocks` 个可见块（含当前块）及不可见位置，统一写 `-inf`。默认 forced 配置为 `1/9`，`sm_scale` 默认 `1/sqrt(128)`。按「每中心 MaxHead → 乘该中心 scale → MaxCenter → 乘 `sm_scale * log2(e)`」计算。

`page_table [B, max_pages]` 每页对应 128 个原始 token。调用方为要访问的完整块预留有效物理页，保证追加写入的位置由本请求独占，并在同一 stream 或用 event 排序缓存读写。试探追加时保留已接受的原始 tail 及长度。若只接受了试探 chunk 的一部分，按接受的原始 K 重放追加以提交正确的尾块。截断到接受长度的后续打分只访问完整的历史块，重新补满块时覆盖之前试探生成的中心。

当前入口面向模型归一化后的有限 Q、K 和训练得到的 probe，返回完整 FP32 score 面。调用方可按 query 窗口控制长序列的工作区。数值与性能验证分别进行，本版精度参照 Q8K8 的量化和 score 定义。
