#pragma once

#include "msa2_stage3_attention.cuh"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

// Operations within a row/tile. The two launchers own their traversal,
// prefetch and pending-PV lifetime independently.

// BM64 can fetch Q directly in MMAC order before the scale and row loads.
__device__ __forceinline__ void load_half_query(const uint64_t* q, int wave, int lane, Query<1>& query) {
    const int head = wave * kMmacM + lane % kMmacM;
    const int octet = lane / kMmacM;
    #pragma unroll
    for (int d = 0; d < kQFragments; ++d)
        query[0][d] = __builtin_bit_cast(Fragment, q[head * (kQkDim / kPack) + 4 * d + octet]);
}

template<bool Compact, bool Packed, bool TryVerify = false>
__device__ __forceinline__ Row start_query(
    const AttentionParams& p, int row, const uint64_t* q, Panel* tile, int wave, int lane) {
    static_assert(!Packed || Compact);
    // Only compact BM128 waves stage two Q groups in the same four LDS slots.
    // BM64 already starts at its half of the heads.
    const auto* wave_q = Compact ? q + wave * 2 * kMmacM * (kQkDim / kPack) : q;
    // Resolve ragged/flat rows before issuing Q0 so that metadata
    // stays on scalar loads. For one paged request all addresses are
    // known up front, so the range checks can run under Q0 instead.
    const bool single = Compact && p.batch == 1 && (Packed || !p.kv_indptr);
    Row r;
    if (!single) r = query_row<Packed, TryVerify>(p, row);
    const int valid = single ? p.lengths[row] : 0;
    const int first = single ? p.cu_q[0] : 0;
    const int last = single ? p.cu_q[1] : 0;
    const int len = single ? p.seq_lens[0] : 0;
    if constexpr (Compact) load_block(Packed ? aligned_mls_ptr(wave_q) : wave_q, kMmacM, tile, wave, lane);
    if (single) {
        const bool live = valid > 0 && valid <= kTopK && first >= 0 && first <= row &&
                          row < last && last <= p.rows && len >= last - first;
        r = live ? Row{0, len - (last - row), valid, 0} : Row{0, -1, 0, 0};
    }
    return r;
}

template<bool Compact, bool Packed, int HeadGroups>
__device__ __forceinline__ BlockMap finish_query(
    const AttentionParams& p, const Row& r, const int* ids, const uint64_t* q,
    Panel* tile, int wave, int lane, Query<HeadGroups>& query) {
    if constexpr (Compact) {
        // Drain Q0 reads before reusing these slots for Q1.
        read_query_block(tile + block_slot(wave), query[0]);
        const auto* q1 = q + (wave * HeadGroups + 1) * kMmacM * (kQkDim / kPack);
        load_block(Packed ? aligned_mls_ptr(q1) : q1, kMmacM, tile, wave, lane);
    }
    // The second Q group uses the same four panels as a full K
    // block. Issue its DS reads before the page lookups.
    Words second[kPanels];
    const auto issue_query = [&]() {
        if constexpr (Compact) {
            __builtin_amdgcn_s_waitcnt(kWaitTileLoads);
            read_k_group<KSpan{0, 0, 0, kPanels}>(tile + block_slot(wave), second);
        }
    };
    const BlockMap blocks = resolve_row_blocks<HeadGroups == 2, Compact, Packed>(p, r, ids, lane, issue_query);
    if constexpr (Compact) {
        // Finish reading the private Q slots before the first KV write.
        __builtin_amdgcn_s_waitcnt(kWaitLdsReads);
        unpack_query(second, query[1]);
    } else if constexpr (HeadGroups == 2) {
        load_query(q, tile, wave, lane, query);
    }
    return blocks;
}

// Compact and double-buffered loops issue the first MLS before the loop.
// In the compact case, retain the second block for the 12 KiB suffix.
struct FirstTile {
    Block hi;
    bool empty;
    uint32_t mask;
};

template<bool Compact, bool Packed>
__device__ __forceinline__ FirstTile prefetch_first(
    const uint64_t* kv, Panel* tile, const BlockMap& blocks, int first, int wave, int lane) {
    FirstTile result{};
    result.mask = blocks.full_mask(first);
    const bool full = result.mask == kFullTileMask;
    if constexpr (Compact) {
        result.empty = blocks.empty(first);
        if (!result.empty)
            result.hi = load_compact_tile<Packed>(kv, tile, blocks, first, full, wave, lane, false);
    } else {
        load_kv_tile<true, Packed>(kv, tile, blocks, first, full, wave, lane);
    }
    return result;
}

template<int HeadGroups>
using Numerator = Accum[HeadGroups][kVFragments];

template<bool Compact, int HeadGroups>
__device__ __forceinline__ void init_output(Numerator<HeadGroups>& numerator, float (&maximum)[HeadGroups]) {
    if constexpr (Compact) {
        // Keep a single zero vector in VGPRs for empty rows and tiles.
        Accum zero{};
        asm volatile("" : "+v"(zero));
        #pragma unroll
        for (int m = 0; m < HeadGroups; ++m) {
            #pragma unroll
            for (int d = 0; d < kVFragments; ++d) numerator[m][d] = zero;
        }
    }
    #pragma unroll
    for (int m = 0; m < HeadGroups; ++m) maximum[m] = -INFINITY;
}

constexpr int kLastPanel = kValuePanels - 1;

template<bool Split, bool Compact, bool Prioritize, int HeadGroups>
__device__ __forceinline__ void finish_pv(
    PVGroup<HeadGroups> (&pending)[2], Numerator<HeadGroups>& numerator, bool defer_last = false) {
    if constexpr (Prioritize && !Compact) hute::set_warp_priority<1>();
    accumulate_pv<Split, true>(pending[0], numerator);
    // On a compact tile transition, do 40 MMACs under the next
    // MLS and keep priority 1 until the first K reads. Reverse PV
    // leaves V columns 0..63 of the final group in registers.
    if (Compact && defer_last) {
        accumulate_pv<false, true, false, 0, kLastPanel>(pending[1], numerator);
        return;
    }
    accumulate_pv<Split, true>(pending[1], numerator);
    if constexpr (Prioritize) hute::set_warp_priority<0>();
}

template<bool Split, bool Compact, bool Packed, bool Prioritize, int HeadGroups>
__device__ __forceinline__ void compute_qk(
    const AttentionParams& p, Panel* tile, const Query<HeadGroups>& query, int wave, int lane,
    Block hi_block, bool full, bool have_pending, PVGroup<HeadGroups> (&pending)[2],
    Numerator<HeadGroups>& numerator, PVGroup<HeadGroups> (&early)[2], Scores<HeadGroups>& scores) {
    // Keep a single priority across the entire QK reduction,
    // including both MLS phases of the compact tile.
    if constexpr (Prioritize && !Compact) hute::set_warp_priority<2>();
    if constexpr (Compact) {
        // Phase 1 holds N64 x D256 plus the next N64 x D64.
        // Consume the first 128 channels of the former and all 64
        // of the latter. Save D64..127 of the first N64 in VGPRs
        // for PV before overwriting those slots.
        constexpr KPlan<3> prefix{{{0, 0, 0, 2}, {8, 2, 0, 2}, {16, 4, 0, 1}}};

        // The first four K reads can overlap the previous tile's
        // final eight PV MMACs. All V operands are already in VGPRs.
        Words regs[2][4];
        read_k_group<prefix.spans[0]>(tile, regs[0]);
        hute::set_warp_priority<2>();
        if (have_pending) {
            accumulate_pv<false, true, false, kLastPanel>(pending[1], numerator);
            __builtin_amdgcn_sched_barrier(0);
        }
        qk_step<prefix, 0>(tile, query, scores, regs, [&]() {
            early[0].v[0] = read_v_panel<true, 0, 0>(tile);
            __builtin_amdgcn_sched_barrier(0);
        });
        early[1].v[0] = read_v_panel<true, 1, 0>(tile);
        // Keep the remaining prefix MMACs ahead of the LDS handoff.
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();

        // Phase 2 overwrites exactly those 12 KiB. Overlap its MLS
        // with QK on the remaining 8 KiB of the first N64.
        const auto* src = p.kv + hi_block.base;
        if (Packed ? full : full_mls_tile(p.kv, full)) {
            load_pair<true>(aligned_mls_ptr(src), kBlockTokens, tile + 16 + wave,
                            tile + block_slot(wave), lane);
        } else {
            load_pair<true>(Packed ? aligned_mls_ptr(src) : src, hi_block.count, tile + 16 + wave,
                            tile + block_slot(wave), lane);
        }
        constexpr KPlan<4> left{{{4, 0, 2, 2}, {6, 1, 2, 2}, {12, 2, 2, 2}, {14, 3, 2, 2}}};
        qk_pipeline<2, left>(tile, query, scores, [] {});
        wait_kv_tile();
        constexpr KPlan<6> right{{
            {16, 4, 1, 1}, {18, 6, 1, 1}, {0, 4, 2, 2},
            {2, 5, 2, 2}, {8, 6, 2, 2}, {10, 7, 2, 2},
        }};
        qk_pipeline<2, right>(tile, query, scores, [] {});
    } else {
        constexpr KPlan<kBlocksPerTile> all{{
            {0, 0, 0, 4}, {2, 1, 0, 4}, {8, 2, 0, 4}, {10, 3, 0, 4},
            {16, 4, 0, 4}, {18, 5, 0, 4}, {24, 6, 0, 4}, {26, 7, 0, 4},
        }};
        if constexpr (HeadGroups == 2 || Split) qk_pipeline<4, all>(tile, query, scores, [] {});
        else qk_full(tile, query, scores, all.spans);
    }
    if constexpr (Prioritize) hute::set_warp_priority<0>();
}

template<bool Split, bool Compact, bool SeparateHeads = false, bool Initial = false, int HeadGroups>
__device__ __forceinline__ void update_softmax(
    const BlockMap& blocks, int first, int octet, uint32_t full_mask, Panel* tile,
    float alpha, float p_scale, Scores<HeadGroups>& scores, Numerator<HeadGroups>& numerator,
    float (&maximum)[HeadGroups], float (&denominator)[HeadGroups],
    PVGroup<HeadGroups> (&early)[2], PVGroup<HeadGroups> (&pending)[2]) {
    // Compact already saved this panel. BM128 split uses the
    // registers for score reduction before issuing the V reads.
    constexpr bool late_v = Split && HeadGroups == 2;
    if constexpr (!Compact && !late_v)
        early[0].v[0] = read_v_panel<false, 0, 0>(tile);
    if (full_mask != kFullTileMask) mask_scores<Compact>(blocks, first, octet, full_mask, scores);

    // Quantize P once per N128, including the tail.
    float maxima[HeadGroups];
    #pragma unroll
    for (int m = 0; m < HeadGroups; ++m) maxima[m] = score_max<Split, Compact>(scores[m]);
    Fragment prob[HeadGroups][kGroups];
    softmax<Split, false, Initial>(maxima[0], alpha, p_scale, scores[0], numerator[0],
                                   maximum[0], denominator[0], prob[0]);
    if constexpr (HeadGroups == 2) {
        // For double-buffered BM128 prefill, schedule each reduction as
        // a group. This is a compiler fence, not an LDS rendezvous.
        if constexpr (SeparateHeads) __builtin_amdgcn_sched_barrier(0);
        softmax<Split, Compact, Initial>(maxima[1], alpha, p_scale, scores[1], numerator[1],
                                         maximum[1], denominator[1], prob[1]);
    }

    #pragma unroll
    for (int m = 0; m < HeadGroups; ++m) {
        early[0].p[m] = prob[m][0];
        early[1].p[m] = prob[m][1];
        pending[0].p[m] = prob[m][2];
        pending[1].p[m] = prob[m][3];
    }
}

template<bool Split, bool Compact, bool Prioritize, int HeadGroups>
__device__ __forceinline__ void start_pv(
    Panel* tile, PVGroup<HeadGroups> (&early)[2], PVGroup<HeadGroups> (&pending)[2],
    Numerator<HeadGroups>& numerator) {
    constexpr bool late_v = Split && HeadGroups == 2;
    // For early V, issue the next group's reads before binding
    // the current operands. This allows partial lgkmcnt waits.
    if constexpr (late_v) {
        read_v_group<false, 0>(tile, early[0].v);
        bind_v_group<false>(early[0].v);
        read_v_group<false, 1>(tile, early[1].v);
        bind_v_group<false>(early[1].v);
    } else {
        early[0].v[1] = read_v_panel<Compact, 0, 1>(tile);
        early[0].v[2] = read_v_panel<Compact, 0, 2>(tile);
        read_v_group<Compact, 1>(tile, early[1].v);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (!Compact) bind_v_group<false>(early[0].v);
    }
    if constexpr (Prioritize) hute::set_warp_priority<3>();
    accumulate_pv<Split, false, Compact>(early[0], numerator);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (!late_v) {
        read_v_group<Compact, 2>(tile, pending[0].v);
        // Keep the reads ahead of the saved-panel MMACs without
        // forcing the second group to be ready yet.
        if constexpr (Compact) __builtin_amdgcn_sched_barrier(0);
        else bind_v_group<false>(early[1].v);
    }
    if constexpr (Compact) {
        // Reuse the first two G1 panels' registers for G3 reads
        // while computing the last eight independent G1 MMACs.
        accumulate_pv<false, false, true, 0, kLastPanel>(early[1], numerator);
        __builtin_amdgcn_sched_barrier(0);
        pending[1].v[0] = read_v_panel<true, 3, 0>(tile);
        pending[1].v[1] = read_v_panel<true, 3, 1>(tile);
        __builtin_amdgcn_sched_barrier(0);
        accumulate_pv<false, false, true, kLastPanel>(early[1], numerator);
        // Carry priority 1 through the next block lookup and MLS
        // issue, including any empty tiles skipped along the way.
        hute::set_warp_priority<1>();
        pending[1].v[2] = read_v_panel<true, 3, 2>(tile);
    } else {
        accumulate_pv<Split>(early[1], numerator);
        if constexpr (Prioritize) hute::set_warp_priority<0>();
        if constexpr (late_v) read_v_group<false, 2>(tile, pending[0].v);
        bind_v_group<false>(pending[0].v);
        read_v_group<false, 3>(tile, pending[1].v);
        if constexpr (Split) bind_v_group<false>(pending[1].v);
    }
}

template<bool Split, int HeadGroups>
__device__ __forceinline__ void store_row(
    const AttentionParams& p, int64_t output_row, int head_base, int octet, float scale,
    float out_scale, const Numerator<HeadGroups>& numerator,
    const float (&maximum)[HeadGroups], const float (&denominator)[HeadGroups]) {
    #pragma unroll
    for (int m = 0; m < HeadGroups; ++m) {
        const int64_t output_head = output_row * kHeads + head_base + m * kMmacM;
        store_output<Split>(p, output_head, octet, scale, out_scale,
                            numerator[m], maximum[m], denominator[m]);
    }
}

#endif  // __gfx938__

}  // namespace
}  // namespace msa2_stage3
