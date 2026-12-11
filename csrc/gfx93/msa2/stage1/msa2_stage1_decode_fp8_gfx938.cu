#include "msa2_stage1_score.cuh"

namespace msa2_stage1 {
namespace {

__global__ void stage1_decode_fp8_gfx938(ScoreParams p) {
#if defined(__gfx938__)
    const int groups_per_row = p.score_stride / kDecodeBlocks;
    const int row_index = blockIdx.x / groups_per_row;
    const int block = (blockIdx.x % groups_per_row) * kDecodeBlocks +
        (threadIdx.x / kWaveSize) * kBlocksPerTile;
    const int lane = threadIdx.x % kWaveSize;
    const QueryRow row = query_row(p, row_index);
    if (block == 0 && lane == 0) p.visible_blocks[row_index] = row.visible;
    const int64_t tile = tile_center(p, row, block);
    const auto* keys = tile >= 0 ? p.k_cache + tile * kHeadDim : nullptr;
    score_tile(p, row_index, row, block, lane, tile, keys);
#else
    __builtin_trap();
#endif
}

}  // namespace

void launch_decode_fp8(const ScoreParams& params, int grid, hipStream_t stream) {
    stage1_decode_fp8_gfx938<<<grid, kThreads, 0, stream>>>(params);
}

}  // namespace msa2_stage1
