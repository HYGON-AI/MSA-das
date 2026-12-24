#pragma once

#include <c10/util/BFloat16.h>
#include <hip/hip_runtime_api.h>

namespace msa2_stage3 {

inline constexpr int kHeads = 128;
inline constexpr int kQkDim = 256;
inline constexpr int kVDim = 192;
inline constexpr int kVOffset = kQkDim - kVDim;
inline constexpr int kTopK = 128;
inline constexpr int kBlockTokens = 16;
inline constexpr int kPageTokens = 128;
inline constexpr int kTileTokens = 128;
inline constexpr float kLog2E = 1.4426950408889634f;

struct AttentionParams {
    const uint64_t* q;
    const uint64_t* kv;
    const int* indices;
    const int* lengths;
    const int* cu_q;
    const int* seq_lens;
    const int* page_table;
    const int* kv_indptr;
    const float* q_scale;
    const float* k_scale;
    const float* v_scale;
    const float* p_scale;
    c10::BFloat16* out;
    float* lse;
    float* partial_o;
    float* partial_lse;
    int64_t kv_size;
    int64_t page_stride;
    int64_t page_width;
    int rows;
    int batch;
    int splits;
    float sm_scale;
};

void launch_prefill(const AttentionParams& params, int compute_units, hipStream_t stream);
void launch_decode(const AttentionParams& params, int compute_units, hipStream_t stream);
void launch_combine(
    const float* partial_o, const float* partial_lse, c10::BFloat16* out, float* lse,
    int rows, int splits, hipStream_t stream);

}  // namespace msa2_stage3
