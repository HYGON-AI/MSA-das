#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

#include <c10/util/BFloat16.h>

namespace msa2_stage1 {

constexpr int kHeadDim = 128;
constexpr int kQHeads = 16;
constexpr int kBlockTokens = 16;
constexpr int kCentersPerBlock = 4;
constexpr int kPageTokens = 128;
constexpr int kBlocksPerPage = kPageTokens / kBlockTokens;
constexpr int kCentersPerPage = kBlocksPerPage * kCentersPerBlock;
constexpr int kTopK = 128;
constexpr int kScoreAlignment = 32;
constexpr int kFp8LoadBytes = 8;
constexpr int kThreads = 256;
constexpr int kWaveSize = 64;
constexpr int kWaves = kThreads / kWaveSize;
constexpr int kBlocksPerTile = 4;
constexpr int kPrefillRows = kWaves;
constexpr int kDecodeBlocks = kWaves * kBlocksPerTile;

struct PageTable {
    const int* ids;
    int width;
    int physical_pages;
};

struct CompressParams {
    const c10::BFloat16* index_k;
    const c10::BFloat16* probe;
    const c10::BFloat16* raw_tail;
    c10::BFloat16* next_tail;
    const int* offsets;
    const int* past_lens;
    uint8_t* k_cache;
    float* k_scale;
    PageTable pages;
    int total_new;
    int max_new;
    int tiles_per_request;
};

struct ScoreParams {
    const int8_t* q;
    const int8_t* k_cache;
    const float* k_scale;
    const int* offsets;
    const int* seq_lens;
    float* score;
    int* visible_blocks;
    PageTable pages;
    int total_q;
    int batch;
    int max_kv_len;
    int score_stride;
    int init_blocks;
    int local_blocks;
    float alpha;
};

void launch_compress_fp8(const CompressParams& params, int grid, hipStream_t stream);
void launch_prefill_fp8(const ScoreParams& params, int grid, hipStream_t stream);
void launch_decode_fp8(const ScoreParams& params, int grid, hipStream_t stream);

}  // namespace msa2_stage1
