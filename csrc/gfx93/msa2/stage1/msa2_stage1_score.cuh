#pragma once

#include <math.h>

#include "msa2_stage1_common.cuh"

namespace msa2_stage1 {

#if defined(__gfx938__)

using Fp8Fragment = int8_t __attribute__((ext_vector_type(kFp8LoadBytes)));
using Accumulator = float __attribute__((ext_vector_type(4)));

struct QueryRow {
    int request;
    int visible;
};

__device__ __forceinline__ QueryRow query_row(const ScoreParams& p, int row) {
    int request = 0;
    int end = p.batch;
    while (request + 1 < end) {
        const int middle = request + (end - request) / 2;
        if (p.offsets[middle] <= row) {
            request = middle;
        } else {
            end = middle;
        }
    }
    const int start = p.offsets[request];
    const int stop = p.offsets[request + 1];
    const int length = p.seq_lens[request];
    if (start < 0 || start > row || stop <= row || stop > p.total_q ||
        length < stop - start || length > p.max_kv_len) {
        __builtin_trap();
    }
    // Bottom-right causal alignment. The final visible block is forced.
    return {request, (length - (stop - row)) / kBlockTokens + 1};
}

__device__ __forceinline__ bool rankable(const ScoreParams& p, QueryRow row, int block) {
    return block >= p.init_blocks && block < row.visible - p.local_blocks;
}

__device__ __forceinline__ bool rankable_tile(const ScoreParams& p, QueryRow row, int block) {
    const int end = row.visible - p.local_blocks;
    return block < end && block + kBlocksPerTile > p.init_blocks && p.init_blocks < end;
}

__device__ __forceinline__ int64_t tile_center(
    const ScoreParams& p, QueryRow row, int block) {
    if (!rankable_tile(p, row, block)) return -1;
    return center_index(physical_page(p.pages, row.request, block), block);
}

#pragma float_control(precise, on, push)
#pragma clang fp contract(off)

// A wave scores one query and 16 centers. In the gfx938 4-interleave layout,
// lane % 16 selects the input row and lane / 16 the K octet. In the output,
// lane % 16 is the query head and the four accumulators belong to one block.
__device__ __forceinline__ void score_tile(
    const ScoreParams& p, int row_index, QueryRow row, int block, int lane,
    int64_t tile, const int8_t* keys) {
    const int lane_row = lane % kQHeads;
    const int octet = lane / kQHeads;
    const int result_block = block + octet;
    float result = -INFINITY;
    if (tile >= 0) {
        const auto* query = p.q +
            (static_cast<int64_t>(row_index) * kQHeads + lane_row) * kHeadDim +
            octet * kFp8LoadBytes;
        const auto* key = keys + lane_row * kHeadDim + octet * kFp8LoadBytes;
        const bool use_key = rankable(p, row, block + lane_row / kCentersPerBlock);
        Accumulator values{};
#pragma unroll
        for (int dim = 0; dim < kHeadDim; dim += 32) {
            const Fp8Fragment q_fragment = *reinterpret_cast<const Fp8Fragment*>(query + dim);
            Fp8Fragment k_fragment{};
            if (use_key) k_fragment = *reinterpret_cast<const Fp8Fragment*>(key + dim);
            values = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                q_fragment, k_fragment, values, true, false);
        }
#pragma unroll
        for (int offset = kQHeads / 2; offset > 0; offset /= 2) {
#pragma unroll
            for (int c = 0; c < kCentersPerBlock; ++c) {
                values[c] = fmaxf(values[c], __shfl_xor(values[c], offset, kWaveSize));
            }
        }
        if (lane_row == 0 && rankable(p, row, result_block)) {
            const auto* scales = p.k_scale + tile + octet * kCentersPerBlock;
            // The scale is shared by heads, and independent across centers.
            // Keep both multiplications separately rounded under the repo build flags.
#pragma unroll
            for (int c = 0; c < kCentersPerBlock; ++c) {
                result = fmaxf(result, values[c] * scales[c]);
            }
            result *= p.alpha;
        }
    }
    if (lane_row == 0) {
        p.score[static_cast<int64_t>(row_index) * p.score_stride + result_block] = result;
    }
}

#pragma float_control(pop)

#endif  // __gfx938__

}  // namespace msa2_stage1
