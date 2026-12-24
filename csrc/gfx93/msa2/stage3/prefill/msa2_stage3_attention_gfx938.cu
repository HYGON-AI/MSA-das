#include "../common/msa2_stage3_tile.cuh"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

// One CTA per packed query row (two for BM64). Start with longer causal
// rows. Tile order within each row is unchanged for P8 rounding.
template<int HeadGroups, bool DoubleBuffer, bool Compact, bool Packed>
__device__ __forceinline__ void prefill_row(const AttentionParams& p, Panel* storage) {
    static_assert(!Compact || (HeadGroups == 2 && !DoubleBuffer));
    constexpr bool prioritize = HeadGroups == 2 && !DoubleBuffer;
    const int row = p.rows - 1 - blockIdx.x;
    const int first_head = HeadGroups == 1 ? blockIdx.z * (kHeads / 2) : 0;
    const int lane = threadIdx.x % kWave;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
    const int octet = lane / kMmacM;
    const int head_base = first_head + wave * HeadGroups * kMmacM + lane % kMmacM;
    const int* ids = p.indices + static_cast<int64_t>(row) * kTopK;
    Query<HeadGroups> query;
    const auto* q = p.q + (static_cast<int64_t>(row) * kHeads + first_head) * (kQkDim / kPack);
    if constexpr (HeadGroups == 1) load_half_query(q, wave, lane, query);

    // Start the scalar loads before resolving the request and its tiles.
    const float qs = *p.q_scale, ks = *p.k_scale, vs = *p.v_scale;
    const float p_scale = p.p_scale ? *p.p_scale : 1.0f;
    const Row r = start_query<Compact, Packed>(p, row, q, storage, wave, lane);
    const int steps = (r.length + kBlocksPerTile - 1) / kBlocksPerTile;
    const bool tail_first = (r.length % kBlocksPerTile != 0) || (r.position % kBlockTokens != kBlockTokens - 1);
    const float scale = p.sm_scale * qs * ks;
    const float alpha = scale * kLog2E;
    const float out_scale = p_scale == 0.0f ? 0.0f : vs / p_scale;

    Numerator<HeadGroups> numerator{};
    float maximum[HeadGroups];
    init_output<Compact>(numerator, maximum);
    float denominator[HeadGroups]{};
    if constexpr (Compact) wait_tile_loads();  // Drain Q0 even for empty rows.
    if (steps > 0) {
        const BlockMap blocks = finish_query<Compact, Packed>(p, r, ids, q, storage, wave, lane, query);
        const auto first_block = [&](int step) {
            return tile_index(step, steps, tail_first) * kBlocksPerTile;
        };
        FirstTile initial{};
        if constexpr (Compact || DoubleBuffer)
            initial = prefetch_first<Compact, Packed>(p.kv, storage, blocks, first_block(0), wave, lane);
        uint32_t prefetched_mask = initial.mask;

        // Overlap the last N64 of PV with the next KV loads. An empty tile
        // leaves the pending groups live until the next valid tile or drain.
        PVGroup<HeadGroups> pending[2];
        bool have_pending = false;
        for (int step = 0; step < steps; ++step) {
            const int first = first_block(step);
            const bool first_compact = Compact && step == 0;
            const uint32_t full_mask = (DoubleBuffer || first_compact) ?
                                       prefetched_mask : blocks.full_mask(first);
            const bool full = full_mask == kFullTileMask;
            const int buffer = DoubleBuffer ? (step & 1) : 0;
            Panel* tile = storage + buffer * kBlocksPerTile * kPanels;
            if constexpr (DoubleBuffer) {
                // This barrier also protects the previous tile from being
                // overwritten. Advance the buffers even for a masked tile.
                wait_kv_tile();
                if (step + 1 < steps) {
                    const int next = first_block(step + 1);
                    prefetched_mask = blocks.full_mask(next);
                    const bool next_full = prefetched_mask == kFullTileMask;
                    Panel* next_tile = storage + (1 - buffer) * kBlocksPerTile * kPanels;
                    load_kv_tile<true>(p.kv, next_tile, blocks, next, next_full, wave, lane);
                }
            }
            if (first_compact ? initial.empty : !full && blocks.empty(first)) continue;
            Block hi_block{};
            if constexpr (Compact) {
                // Separate the LDS handoff from the pending-PV branch.
                // A leading run of empty tiles costs one extra barrier.
                hi_block = first_compact ? initial.hi :
                    load_compact_tile<Packed>(p.kv, tile, blocks, first, full, wave, lane, true);
            } else if constexpr (!DoubleBuffer) {
                load_kv_tile<false>(p.kv, tile, blocks, first, full, wave, lane, have_pending);
            }
            if (have_pending) finish_pv<false, Compact, prioritize>(pending, numerator, Compact);
            if constexpr (!DoubleBuffer) wait_kv_tile<Compact>();

            Scores<HeadGroups> scores{};
            PVGroup<HeadGroups> early[2];
            compute_qk<false, Compact, Packed, prioritize>(p, tile, query, wave, lane, hi_block, full,
                                                           have_pending, pending, numerator, early, scores);
            update_softmax<false, Compact, DoubleBuffer>(
                blocks, first, octet, full_mask, tile, alpha, p_scale, scores, numerator,
                maximum, denominator, early, pending);
            start_pv<false, Compact, prioritize>(tile, early, pending, numerator);
            have_pending = true;
        }
        if (have_pending) finish_pv<false, Compact, prioritize>(pending, numerator);
    }
    store_row<false>(p, row, head_base, octet, scale, out_scale, numerator, maximum, denominator);
}

#endif  // __gfx938__

// Aligned paged KV: compile out flat lookup, page-stride multiplication
// and the 8-byte load path. Actual lengths and page IDs stay device-side.
__global__ __launch_bounds__(256, 1) void long_prefill_kernel(AttentionParams p) {
#if defined(__gfx938__)
    __shared__ Panel storage[20];
    prefill_row<2, false, true, true>(p, storage);
#endif
}

template<int HeadGroups, bool DoubleBuffer, bool Compact = false>
__global__ __launch_bounds__(256, 1) void prefill_kernel(AttentionParams p) {
#if defined(__gfx938__)
    constexpr int slots = Compact ? 20 : (DoubleBuffer ? 2 : 1) * kBlocksPerTile * kPanels;
    __shared__ Panel storage[slots];
    prefill_row<HeadGroups, DoubleBuffer, Compact, false>(p, storage);
#endif
}

}  // namespace

void launch_prefill(const AttentionParams& p, int compute_units, hipStream_t stream) {
    const bool half_heads = p.rows <= compute_units / 2;
    const dim3 grid(p.rows, 1, half_heads ? 2 : 1);
    if (half_heads) {
        prefill_kernel<1, true><<<grid, 256, 0, stream>>>(p);
    } else if (p.rows <= compute_units) {
        prefill_kernel<2, true><<<grid, 256, 0, stream>>>(p);
    } else if (p.rows <= 2 * compute_units) {
        prefill_kernel<2, false><<<grid, 256, 0, stream>>>(p);
    } else {
        // A physical block number must fit in a single lane broadcast.
        constexpr int64_t max_pages = (int64_t{1} << 32) / (kPageTokens / kBlockTokens);
        const auto alignment = reinterpret_cast<uintptr_t>(p.q) | reinterpret_cast<uintptr_t>(p.kv);
        if (p.page_table && p.page_stride == kPageTokens * kQkDim &&
            p.kv_size <= max_pages && (alignment & 15) == 0)
            long_prefill_kernel<<<grid, 256, 0, stream>>>(p);
        else
            prefill_kernel<2, false, true><<<grid, 256, 0, stream>>>(p);
    }
}

}  // namespace msa2_stage3
