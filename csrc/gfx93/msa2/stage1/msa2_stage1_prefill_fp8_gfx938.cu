#include "msa2_stage1_score.cuh"

namespace msa2_stage1 {
namespace {

__global__ void stage1_prefill_fp8_gfx938(ScoreParams p) {
#if defined(__gfx938__)
    const int tiles_per_row = p.score_stride / kBlocksPerTile;
    const int block = (blockIdx.x % tiles_per_row) * kBlocksPerTile;
    const int row_start = (blockIdx.x / tiles_per_row) * kPrefillRows;
    const int row_last = min(row_start + kPrefillRows - 1, p.total_q - 1);
    const int row_index = row_start + threadIdx.x / kWaveSize;
    const int lane = threadIdx.x % kWaveSize;

    const QueryRow first = query_row(p, row_start);
    const QueryRow last = query_row(p, row_last);
    const bool share = first.request == last.request;
    constexpr int kTileBytes = kBlocksPerTile * kCentersPerBlock * kHeadDim;
    static_assert(kTileBytes == kThreads * kFp8LoadBytes);
    alignas(kFp8LoadBytes) __shared__ int8_t shared_keys[kTileBytes];
    int64_t shared_center = -1;
    if (share) {
        shared_center = tile_center(p, last, block);
        if (shared_center >= 0) {
            // Stage the union of centers used by this CTA. The latest query's
            // rankable range contains those of all previous queries in it.
            const auto* source = reinterpret_cast<const Fp8Fragment*>(
                p.k_cache + shared_center * kHeadDim);
            const int slot = threadIdx.x;
            Fp8Fragment payload{};
            const int source_block = block + slot * sizeof(payload) / (kCentersPerBlock * kHeadDim);
            if (rankable(p, last, source_block)) payload = source[slot];
            reinterpret_cast<Fp8Fragment*>(shared_keys)[slot] = payload;
            __syncthreads();
        }
    }
    if (row_index >= p.total_q) return;
    const QueryRow row = query_row(p, row_index);
    if (block == 0 && lane == 0) p.visible_blocks[row_index] = row.visible;
    const int64_t tile = share ? shared_center : tile_center(p, row, block);
    const auto* keys = share ? shared_keys : (tile >= 0 ? p.k_cache + tile * kHeadDim : nullptr);
    // A wave may have no rankable keys even when another wave staged this tile.
    score_tile(p, row_index, row, block, lane, rankable_tile(p, row, block) ? tile : -1, keys);
#else
    __builtin_trap();
#endif
}

}  // namespace

void launch_prefill_fp8(const ScoreParams& params, int grid, hipStream_t stream) {
    stage1_prefill_fp8_gfx938<<<grid, kThreads, 0, stream>>>(params);
}

}  // namespace msa2_stage1
