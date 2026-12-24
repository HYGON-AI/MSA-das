#pragma once

// MSA (MiniMax Sparse Attention) 128/128 public C++ entry points.
//
// This is the single include boundary for every MSA stage. The MSA pass is a
// self-contained addition on top of the DSA / MLA implementation; nothing here
// is used by, or changes the behaviour of, the DSA or dense paths.
//
//   Stage1  msa128_stage1_page_max        打分：每页 max_t (q · k)
//   Stage2  msa128_stage2_topk_select     选页：每 Q 挑 16 个 KV 页
//   Expand  msa128_expand_block_indexes   页 -> token 索引（2048）
//   Stage3  msa128_prefill / msa128_decode  真正的 sparse attention
//
// Phase / kernel selection lives in csrc/gfx93/msa/stage1/ and
// csrc/gfx93/msa/stage3/ so that adding a kernel never touches this header.

#include <cstdint>
#include <optional>

#include <torch/extension.h>

// ==============================  Stage1: page max  ==============================
// MSA Stage1 Dense OnlyScore (gfx938). Port of SparseAttnMode::OnlyScore:
//   max_score[h, page, q] = max_{t in page, visible} (q[h] · k_t)
// MMA is the DSA 16x128x64 indexer; epilogue is MSA page-max.
//
// q: [total_q, Hq, 128] bf16
// k: packed [total_k, Hkv, 128] or paged [pages, Hkv, 128, 128] bf16
// qo_segment_lens / kv_segment_lens: packed varlen [batch]
// kv_indices: packed page table when k is 4D
// qo_offset: per-request causal offset [batch], or scalar via qo_offset
// FP8 (S2): q / k float8_e4m3fn (same layouts), q_scale / k_scale fp32 device tensors of one
//   element (> 0). max_score = page_max(fp8 x fp8 -> fp32) * q_scale * k_scale.
//   gfx938 only; Hkv == 1 or Hq/Hkv % 16 == 0. MSA_STAGE1_FP8_KERNEL=v1|v2|v4|v6|v7|v8 (default v8).
// is_prefill / is_decode / is_verify: phase flags set by the framework; exactly one must be
//   true (default: is_prefill). Picks the kernel family. MSA_STAGE1_KERNEL /
//   MSA_STAGE1_FP8_KERNEL still override.
// returns: [Hq, max_k_tiles, total_q] fp32
//   max_k_tiles = ceil(ceil(max_kv_len/128)/128)*128  (Stage2 align; extra pages -inf)
at::Tensor msa128_stage1_page_max(
    const at::Tensor& q,
    const at::Tensor& k,
    const std::optional<at::Tensor>& k_end,
    bool causal,
    int64_t qo_offset,
    const std::optional<at::Tensor>& qo_segment_lens,
    const std::optional<at::Tensor>& kv_segment_lens,
    const std::optional<at::Tensor>& qo_offset_tensor,
    const std::optional<at::Tensor>& kv_indices,
    int64_t max_kv_len = -1,
    const std::optional<at::Tensor>& q_scale = std::nullopt,
    const std::optional<at::Tensor>& k_scale = std::nullopt,
    bool is_prefill = true,
    bool is_decode = false,
    bool is_verify = false);

// Combined Stage1 + Top16 for fixed-length Prefill, Decode and Verify8.
at::Tensor msa128_select_pages(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& page_table,
    const at::Tensor& k_end, int64_t num_valid_pages, int64_t force_begin_blocks,
    int64_t force_end_blocks, const std::optional<at::Tensor>& q_scale,
    const std::optional<at::Tensor>& k_scale);

// Debug only: cycle counters of the MSA_STAGE1_FP8_KERNEL=v7prof kernel, summed over all waves of
// the launches since the last reset. int64[16]; slot meaning: see ProfSlot in
// msa128_stage1_prefill_fp8_gfx938.cu.
at::Tensor msa128_stage1_fp8_profile(bool reset = true);

// ==============================  Stage2: topk select  ==============================
// MSA Stage2 sparse_topk_select (gfx938).
// Compute kernel is aiter AdaptiveTopK / BlockTopkSort (topk_plain), specialized
// to fp32 / k=16. MSA contract is applied around it:
//   in:  max_score [Hq, max_k_tiles, total_q] fp32
//   out: kv_block_indexes [total_q, Hq, 16] int32, ascending page ids, -1 pad
at::Tensor msa128_stage2_topk_select(
    const at::Tensor& max_score,
    int64_t topk,
    int64_t num_valid_pages,
    int64_t force_begin_blocks,
    int64_t force_end_blocks,
    const std::optional<at::Tensor>& output,
    const std::optional<at::Tensor>& k_end);

// ==============================  Expand: page -> token  ==============================
// MSA page-index → DSA token-index (gfx938).
// Compatibility path for consumers that require token-level indices [..., 2048].
// This kernel performs all MSA addressing: expand, causal/seqused mask,
// page_table / kv_indices remap, physical_page * 128 + offset.
at::Tensor msa128_expand_block_indexes(
    const at::Tensor& kv_block_indexes,
    bool causal,
    const std::optional<at::Tensor>& qo_offset,
    const std::optional<at::Tensor>& seqused_k,
    const std::optional<at::Tensor>& page_table,
    const std::optional<at::Tensor>& kv_indices,
    const std::optional<at::Tensor>& kv_page_indptr,
    const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k,
    const std::optional<at::Tensor>& output,
    int64_t s_q_axis);

// ==============================  Stage3: sparse attention  ==============================
// Stage3 consumes Top16 logical pages with k_end, or legacy Top2048 token indices.
// Both entries are called from the existing sparse_prefill_fwd /
// sparse_decode_fwd pybind symbols, so Python needs no new binding.
// They return false when the request is not an MSA 128/128 shape, so the
// caller falls through to the DSA path untouched.
namespace msa128::stage3 {

// Host-validated views of live device tensors. No lengths or page IDs are
// copied to the host, including on graph capture.
struct PageMap {
    const int* k_end = nullptr;
    const int* table = nullptr;
    const int* indptr = nullptr;
    const int* cu_q = nullptr;
    int batch = 0;
    int width = 0;
    int stride = 0;
    int page_rows = 128;  // distance between adjacent physical pages in KV row strides
};

struct PrefillArgs {
    const at::Tensor& q;             // [s_q, h_q, 128] bf16 or fp8
    const at::Tensor& kv;            // [s_kv, h_kv, 128] or [pages, 128, h_kv, 128] (K)
    const at::Tensor& v;             // same layout as K
    const at::Tensor& indices;       // [s_q, h_kv, 2048 or 16] int32
    float sm_scale;
    int d_v;
    const std::optional<at::Tensor>& attn_sink;
    const std::optional<at::Tensor>& topk_length;
    const std::optional<at::Tensor>& q_scale;
    const std::optional<at::Tensor>& k_scale;
    const std::optional<at::Tensor>& v_scale;
    const std::optional<at::Tensor>& p_scale;
    at::Tensor& out;
    at::Tensor& max_logits;
    at::Tensor& lse;
    PageMap pages{};
};

// Returns true when MSA ran (out/max_logits/lse filled), false when the shape
// is not MSA and the caller must use the DSA path.
bool prefill(const PrefillArgs& args);

struct DecodeArgs {
    const at::Tensor& q;             // [b, s_q, h_q, 128]
    const at::Tensor& kv;            // [num_blocks, page_size, h_kv, 128]
    const at::Tensor& indices;       // [b, s_q, h_kv, 2048 or 16]
    const std::optional<at::Tensor>& topk_length;
    const std::optional<at::Tensor>& attn_sink;
    const std::optional<at::Tensor>& v;
    const std::optional<at::Tensor>& q_scale;
    const std::optional<at::Tensor>& k_scale;
    const std::optional<at::Tensor>& v_scale;
    const std::optional<at::Tensor>& p_scale;
    int d_v;
    float sm_scale;
    PageMap pages{};
};

// Returns an empty tuple when the request is not MSA.
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
decode(DecodeArgs& args,
       std::optional<at::Tensor>& tile_scheduler_metadata,
       std::optional<at::Tensor>& num_splits);

// Compact shape predicate shared by both entries and by the Python adapter.
bool is_msa128_shape(int64_t d_qk, int64_t d_v, int64_t h_q, int64_t h_kv, int64_t topk);

}  // namespace msa128::stage3
