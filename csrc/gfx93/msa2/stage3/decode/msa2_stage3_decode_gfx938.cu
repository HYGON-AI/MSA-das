#include "../common/msa2_stage3_tile.cuh"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

__device__ __forceinline__ BlockMap resolve_split_blocks(
    const AttentionParams& p, const Row& row, const int* indices, int lane,
    int begin, int end, int steps, bool tail_first, int forecast) {
    // The longest split contains eight N128 tiles. Resolve only this
    // split, in traversal order, including a possible tail at step 0.
    const int step = begin + lane / kBlocksPerTile;
    const int slot = tile_index(step, steps, tail_first) * kBlocksPerTile + lane % kBlocksPerTile;
    const int id = row.length == kTopK && !tail_first ? forecast :
                    (step < end && slot < row.length ? indices[slot] : -1);
    int page = -1;
    if (p.page_table) {
        const uint32_t logical = static_cast<uint32_t>(id) / kBlocksPerPage;
        if (logical < p.page_width) page = p.page_table[row.request * p.page_width + logical];
    }
    const Block b = step < end ? resolve_block<true>(p, row, indices, slot, id, page) : Block{0, 0};
    const uint64_t full = __ballot(b.count == kBlockTokens);
    return {b, b, full, full};
}

#endif  // __gfx938__

// Short queries may also run without splitting. Keep those CTAs here so
// single-split decode can be tuned independently of the prefill traversal.
template<bool Split, int HeadGroups, bool DoubleBuffer = false, bool Compact = false,
         bool Prioritize = !DoubleBuffer>
__global__ __launch_bounds__(256, 1) void decode_kernel(AttentionParams p) {
#if defined(__gfx938__)
    static_assert(!Compact || (!Split && !DoubleBuffer && HeadGroups == 2));
    constexpr bool half_heads = HeadGroups == 1;
    const int row = Split ? blockIdx.y : p.rows - 1 - blockIdx.x;
    const int split = Split ? blockIdx.x / (half_heads ? 2 : 1) : 0;
    const int lane = threadIdx.x % kWave;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
    const int octet = lane / kMmacM;
    const int first_head = half_heads ? (Split ? blockIdx.x % 2 : blockIdx.z) * (kHeads / 2) : 0;
    const int head_base = first_head + wave * HeadGroups * kMmacM + lane % kMmacM;
    constexpr int slots = Compact ? 20 : kBlocksPerTile * kPanels;
    __shared__ Panel storage[DoubleBuffer ? 2 : 1][slots];

    const int* ids = p.indices + static_cast<int64_t>(row) * kTopK;
    // Overlap the common full-row ID fetch with Q and the row metadata.
    // Inactive lanes wrap inside the 128-slot row and never contribute.
    const int shift = Split ? __builtin_ctz(p.splits) : 0;
    const int slot = ((kTopK * split) >> shift) + lane;
    const int forecast = Split ? ids[slot & (kTopK - 1)] : -1;
    Query<HeadGroups> query;
    const auto* q = p.q + (static_cast<int64_t>(row) * kHeads + first_head) * (kQkDim / kPack);
    if constexpr (HeadGroups == 1) load_half_query(q, wave, lane, query);

    // Start the scalar loads before resolving the request and its tiles.
    const float qs = *p.q_scale, ks = *p.k_scale, vs = *p.v_scale;
    const float p_scale = p.p_scale ? *p.p_scale : 1.0f;
    const Row r = start_query<Compact, false>(p, row, q, storage[0], wave, lane);
    const int steps = (r.length + kBlocksPerTile - 1) / kBlocksPerTile;
    const int begin = Split ? (steps * split) >> shift : 0;
    const int end = Split ? (steps * (split + 1)) >> shift : steps;
    const bool tail_first = (r.length % kBlocksPerTile != 0) || (r.position % kBlockTokens != kBlockTokens - 1);
    const float scale = p.sm_scale * qs * ks;
    const float alpha = scale * kLog2E;
    const float out_scale = p_scale == 0.0f ? 0.0f : vs / p_scale;

    Numerator<HeadGroups> numerator{};
    float maximum[HeadGroups];
    init_output<Compact>(numerator, maximum);
    float denominator[HeadGroups]{};
    if constexpr (Compact) wait_tile_loads();  // Drain Q0 even for empty rows.
    if (begin < end) {
        BlockMap blocks;
        if constexpr (Split) {
            blocks = resolve_split_blocks(p, r, ids, lane, begin, end, steps, tail_first, forecast);
            if constexpr (!half_heads) load_query(q, storage[0], wave, lane, query);
        } else {
            blocks = finish_query<Compact, false>(p, r, ids, q, storage[0], wave, lane, query);
        }

        // Split maps are already in traversal order. One slot per lane
        // covers even the longest split (eight N128 tiles).
        const auto first_block = [&](int step) {
            return (Split ? step - begin : tile_index(step, steps, tail_first)) * kBlocksPerTile;
        };

        FirstTile initial{};
        if constexpr (Compact || DoubleBuffer)
            initial = prefetch_first<Compact, false>(p.kv, storage[0], blocks, first_block(begin), wave, lane);
        uint32_t prefetched_mask = initial.mask;

        PVGroup<HeadGroups> pending[2];
        bool have_pending = false;
        for (int step = begin; step < end; ++step) {
            const int first = first_block(step);
            const bool first_compact = Compact && step == begin;
            const uint32_t full_mask = (DoubleBuffer || first_compact) ?
                                       prefetched_mask : blocks.full_mask(first);
            const bool full = full_mask == kFullTileMask;
            const int buffer = DoubleBuffer ? ((step - begin) & 1) : 0;
            Panel* tile = storage[buffer];
            if constexpr (DoubleBuffer) {
                // This barrier also protects the previous tile from being
                // overwritten. Advance the buffers even for a masked tile.
                wait_kv_tile();
                if (step + 1 < end) {
                    const int next = first_block(step + 1);
                    prefetched_mask = blocks.full_mask(next);
                    const bool next_full = prefetched_mask == kFullTileMask;
                    load_kv_tile<true>(p.kv, storage[1 - buffer], blocks, next, next_full, wave, lane);
                }
            }
            if (first_compact ? initial.empty : !full && blocks.empty(first)) continue;
            Block hi_block{};
            if constexpr (Compact) {
                hi_block = first_compact ? initial.hi :
                    load_compact_tile<false>(p.kv, tile, blocks, first, full, wave, lane, true);
            } else if constexpr (!DoubleBuffer) {
                load_kv_tile<false>(p.kv, tile, blocks, first, full, wave, lane, have_pending);
            }
            if (have_pending) finish_pv<Split, Compact, Prioritize>(pending, numerator, Compact);
            if constexpr (!DoubleBuffer) wait_kv_tile<Compact>();

            Scores<HeadGroups> scores{};
            PVGroup<HeadGroups> early[2];
            compute_qk<Split, Compact, false, Prioritize>(p, tile, query, wave, lane, hi_block, full,
                                                          have_pending, pending, numerator, early, scores);
            update_softmax<Split, Compact>(
                blocks, first, octet, full_mask, tile, alpha, p_scale, scores, numerator,
                maximum, denominator, early, pending);
            start_pv<Split, Compact, Prioritize>(tile, early, pending, numerator);
            if constexpr (DoubleBuffer && Split) {
                // The next MLS is already in flight on short splits.
                finish_pv<Split, Compact, Prioritize>(pending, numerator);
            } else {
                have_pending = true;
            }
        }
        if (have_pending) finish_pv<Split, Compact, Prioritize>(pending, numerator);
    }
    const int64_t output_row = Split ? static_cast<int64_t>(row) * p.splits + split : row;
    store_row<Split>(p, output_row, head_base, octet, scale, out_scale, numerator, maximum, denominator);
#endif
}

}  // namespace

void launch_decode(const AttentionParams& params, int compute_units, hipStream_t stream) {
    // Give small grids two CTAs per row/split. Single-split CTAs process
    // the entire KV selection, so retain BM128 once BM64 would need a
    // second CTA per CU. Shorter splits benefit from both resident CTAs.
    const int half_head_limit = compute_units / (params.splits == 1 ? 2 : params.splits);
    const bool half_heads = params.rows <= half_head_limit;
    const dim3 grid = params.splits > 1 ?
        dim3(params.splits * (half_heads ? 2 : 1), params.rows) : dim3(params.rows, 1, half_heads ? 2 : 1);
    // Double-buffer KV only when the grid fits in one CTA per CU.
    // Larger grids can use the second 32 KiB for another resident CTA.
    if (params.splits > 1) {
        if (params.rows <= half_head_limit / 2)
            decode_kernel<true, 1, true><<<grid, 256, 0, stream>>>(params);
        else if (half_heads)
            decode_kernel<true, 1><<<grid, 256, 0, stream>>>(params);
        // On 72 CUs, the first BM128 grids (76-96 CTAs with S=4)
        // benefit from normal wave priority. For larger grids, favor
        // QK (2) and early PV (3) over pending PV (1) under the next MLS.
        else if (3LL * params.rows * params.splits <= 4LL * compute_units)
            decode_kernel<true, 2, false, false, false><<<grid, 256, 0, stream>>>(params);
        else
            decode_kernel<true, 2><<<grid, 256, 0, stream>>>(params);
    } else if (half_heads) {
        decode_kernel<false, 1, true><<<grid, 256, 0, stream>>>(params);
    } else if (params.rows <= compute_units) {
        decode_kernel<false, 2, true><<<grid, 256, 0, stream>>>(params);
    } else if (params.rows > 2 * compute_units) {
        // Large single-split grids benefit from three resident CTAs per CU.
        decode_kernel<false, 2, false, true><<<grid, 256, 0, stream>>>(params);
    } else {
        decode_kernel<false, 2><<<grid, 256, 0, stream>>>(params);
    }
}

}  // namespace msa2_stage3
