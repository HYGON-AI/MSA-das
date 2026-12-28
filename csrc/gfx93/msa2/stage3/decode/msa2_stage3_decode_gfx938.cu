#include "../common/msa2_stage3_tile.cuh"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

template<bool Packed>
__device__ __forceinline__ BlockMap resolve_split_blocks(
    const AttentionParams& p, const Row& row, const int* indices, int lane,
    int begin, int end, int steps, bool tail_first, int forecast) {
    // The longest split contains eight N128 tiles. Resolve only this
    // split, in traversal order, including a possible tail at step 0.
    const int step = begin + lane / kBlocksPerTile;
    const int slot = tile_index(step, steps, tail_first) * kBlocksPerTile + lane % kBlocksPerTile;
    int id;
    if (row.length == kTopK && (tail_first || p.splits >= 4)) {
        // The prefetch starts one tile early. For normal order the next
        // eight lanes have our IDs. S=2 needs all 64 lanes, so fall back
        // to exact loads in that case and for variable-length selections.
        const int source = (lane + kBlocksPerTile) & (kWave - 1);
        id = tail_first ? forecast : __builtin_amdgcn_ds_bpermute(4 * source, forecast);
    } else {
        id = step < end && slot < row.length ? indices[slot] : -1;
    }
    int page = -1;
    if (Packed || p.page_table) {
        const uint32_t logical = static_cast<uint32_t>(id) / kBlocksPerPage;
        if (logical < p.page_width) page = p.page_table[row.request * p.page_width + logical];
    }
    const Block b = step < end ? resolve_block<true, Packed>(p, row, indices, slot, id, page) : Block{0, 0};
    const uint64_t full = __ballot(b.count == kBlockTokens);
    return {b, b, full, full};
}

#endif  // __gfx938__

enum class DecodeMode { Direct, Compact, Split, SingleTile };

// Short queries may also run without splitting. Keep those CTAs here so
// single-split decode can be tuned independently of the prefill traversal.
template<DecodeMode Mode, int HeadGroups, bool DoubleBuffer = false, bool Packed = false,
         bool Prioritize = !DoubleBuffer && Mode != DecodeMode::SingleTile, bool TryVerify = false>
__global__ __launch_bounds__(256, 1) void decode_kernel(AttentionParams p) {
#if defined(__gfx938__)
    constexpr bool Compact = Mode == DecodeMode::Compact;
    constexpr bool SingleTile = Mode == DecodeMode::SingleTile;
    constexpr bool Split = Mode == DecodeMode::Split || SingleTile;
    static_assert(!Packed || Split);
    static_assert(!Compact || (!DoubleBuffer && HeadGroups == 2));
    static_assert(!SingleTile || (Split && !DoubleBuffer && kTopK == 16 * kBlocksPerTile));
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
    // Fetch the tail-first order while Q and row metadata are in flight.
    // S=16 needs just two groups of eight IDs for both possible orders.
    const int shift = SingleTile ? 4 : (Split ? __builtin_ctz(p.splits) : 0);
    const int local = SingleTile ? lane % (2 * kBlocksPerTile) : lane;
    const int slot = ((kTopK * split) >> shift) + local - kBlocksPerTile;
    const int forecast = Split ? ids[slot & (kTopK - 1)] : -1;
    Query<HeadGroups> query;
    const auto* q = p.q + (static_cast<int64_t>(row) * kHeads + first_head) * (kQkDim / kPack);
    if constexpr (HeadGroups == 1) load_half_query(q, wave, lane, query);

    // Start the scalar loads before resolving the request and its tiles.
    const float qs = *p.q_scale, ks = *p.k_scale, vs = *p.v_scale;
    const float p_scale = p.p_scale ? *p.p_scale : 1.0f;
    const Row r = start_query<Compact, false, TryVerify>(p, row, q, storage[0], wave, lane);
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
            blocks = resolve_split_blocks<Packed>(p, r, ids, lane, begin, end, steps, tail_first, forecast);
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
            initial = prefetch_first<Compact, Packed>(p.kv, storage[0], blocks, first_block(begin), wave, lane);
        uint32_t prefetched_mask = initial.mask;

        PVGroup<HeadGroups> pending[2];
        bool have_pending = false;
        // With 16 splits a nonempty slice holds exactly one N128 tile.
        // Expose that bound to remove the loop and the LDS reuse barrier.
        const int limit = SingleTile ? begin + 1 : end;
        for (int step = begin; step < limit; ++step) {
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
                    load_kv_tile<true, Packed>(p.kv, storage[1 - buffer], blocks, next, next_full, wave, lane);
                }
            }
            if (first_compact ? initial.empty : !full && blocks.empty(first)) continue;
            Block hi_block{};
            if constexpr (Compact) {
                hi_block = first_compact ? initial.hi :
                    load_compact_tile<false>(p.kv, tile, blocks, first, full, wave, lane, true);
            } else if constexpr (!DoubleBuffer) {
                load_kv_tile<false, Packed>(p.kv, tile, blocks, first, full, wave, lane, have_pending);
            }
            if (have_pending) finish_pv<Split, Compact, Prioritize>(pending, numerator, Compact);
            if constexpr (!DoubleBuffer) wait_kv_tile<Compact>();

            Scores<HeadGroups> scores{};
            PVGroup<HeadGroups> early[2];
            compute_qk<Split, Compact, false, Prioritize>(p, tile, query, wave, lane, hi_block, full,
                                                          have_pending, pending, numerator, early, scores);
            update_softmax<Split, Compact, false, SingleTile>(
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

template<bool Packed>
void launch_split(const AttentionParams& p, int compute_units, hipStream_t stream) {
    // BM64 uses two CTAs per split. Double-buffer only if each CTA
    // can have an entire CU and there is a second tile to prefetch.
    const int half_head_limit = compute_units / p.splits;
    const bool half_heads = p.rows <= half_head_limit;
    const dim3 grid(p.splits * (half_heads ? 2 : 1), p.rows);
    if (p.splits == 16) {
        if (half_heads)
            decode_kernel<DecodeMode::SingleTile, 1, false, Packed><<<grid, 256, 0, stream>>>(p);
        else
            decode_kernel<DecodeMode::SingleTile, 2, false, Packed><<<grid, 256, 0, stream>>>(p);
    } else if (p.rows <= half_head_limit / 2) {
        decode_kernel<DecodeMode::Split, 1, true, Packed><<<grid, 256, 0, stream>>>(p);
    } else if (half_heads) {
        decode_kernel<DecodeMode::Split, 1, false, Packed><<<grid, 256, 0, stream>>>(p);
    } else if (3LL * p.rows * p.splits <= 4LL * compute_units) {
        // Normal priority for the first BM128 grids (76-96 CTAs with S=4).
        decode_kernel<DecodeMode::Split, 2, false, Packed, false><<<grid, 256, 0, stream>>>(p);
    } else {
        decode_kernel<DecodeMode::Split, 2, false, Packed><<<grid, 256, 0, stream>>>(p);
    }
}

// Restrict the Verify8 lookup to paged, unsplit BM128 grids. Keep
// the other kernels free of the extra metadata loads and branches.
template<bool TryVerify>
void launch_direct(const AttentionParams& params, int compute_units, hipStream_t stream) {
    const dim3 grid(params.rows);
    if (params.rows <= compute_units) {
        decode_kernel<DecodeMode::Direct, 2, true, false, false, TryVerify><<<grid, 256, 0, stream>>>(params);
    } else if (params.rows > 2 * compute_units) {
        // Large single-split grids benefit from three resident CTAs per CU.
        decode_kernel<DecodeMode::Compact, 2, false, false, true, TryVerify><<<grid, 256, 0, stream>>>(params);
    } else {
        decode_kernel<DecodeMode::Direct, 2, false, false, true, TryVerify><<<grid, 256, 0, stream>>>(params);
    }
}

}  // namespace

void launch_decode(const AttentionParams& params, int compute_units, hipStream_t stream) {
    if (params.splits > 1) {
        // Broadcast a 32-bit physical block number for tightly packed KV.
        // Q retains its independent alignment checks.
        constexpr int64_t max_pages = (int64_t{1} << 32) / (kPageTokens / kBlockTokens);
        if (params.page_table && params.page_stride == kPageTokens * kQkDim &&
            params.kv_size <= max_pages && (reinterpret_cast<uintptr_t>(params.kv) & 15) == 0)
            launch_split<true>(params, compute_units, stream);
        else
            launch_split<false>(params, compute_units, stream);
        return;
    }

    if (params.rows <= compute_units / 2) {
        const dim3 grid(params.rows, 1, 2);
        decode_kernel<DecodeMode::Direct, 1, true><<<grid, 256, 0, stream>>>(params);
    } else if (params.rows == 8LL * params.batch && params.page_table) {
        launch_direct<true>(params, compute_units, stream);
    } else {
        launch_direct<false>(params, compute_units, stream);
    }
}

}  // namespace msa2_stage3
