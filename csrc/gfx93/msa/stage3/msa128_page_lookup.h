#pragma once

#include <type_traits>

#include "api/msa128.h"
#include "gfx93/msa/common/msa_utils.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/flash.h"

namespace flash {

// The token-index kernels retain their original argument type. Only the
// page variants read these extra fields.
struct Msa128PageParams : Flash_fwd_mla_params_dsa {
    msa128::stage3::PageMap pages;
};

template<typename Params>
inline constexpr bool msa128_page_input = std::is_same_v<Params, Msa128PageParams>;

// In a short causal prefill, later query tiles usually have more KV
// work. Start there once the grid spans more than 64 CTAs per KV head.
// The sparse window is already saturated on long contexts.
template<typename Params>
__device__ __forceinline__ int msa128_prefill_tile(const Params& p) {
    if constexpr (msa128_page_input<Params>) {
        if (p.max_seqlen > 256 && p.seqlen_k <= p.topk) {
            return gridDim.x - 1 - blockIdx.x;
        }
    }
    return blockIdx.x;
}

struct Msa128Page {
    int base;
    int count;
};

// Resolve a logical page in the row's request, then clip both the causal
// prefix and the last physical page. Invalid lanes never dereference the map.
__device__ __forceinline__ Msa128Page msa128_lookup_page(
        const Msa128PageParams& params, const int* ids, int slot, int batch, int query) {
    const auto& p = params.pages;
    const int end = p.k_end[batch * params.max_seqlen + query];
    if (p.cu_q && p.batch > 1) {
        int hi = p.batch;
        while (hi > batch + 1) {
            const int mid = batch + (hi - batch) / 2;
            if (p.cu_q[mid] <= query) batch = mid;
            else hi = mid;
        }
    }
    const int logical = slot < 16 ? ids[slot] : -1;
    if (logical < 0 || end <= 0 || logical > (end - 1) / 128) return {0, 0};
    int physical = logical;
    if (p.indptr) {
        const int begin = p.indptr[batch];
        const int stop = p.indptr[batch + 1];
        if (begin < 0 || stop < begin || stop > p.width || logical >= stop - begin) return {0, 0};
        physical = p.table[begin + logical];
    } else if (p.table) {
        if (logical >= p.width) return {0, 0};
        physical = p.table[int64_t(batch) * p.stride + logical];
    }
    if (physical < 0 || physical > (params.seqlen_k - 1) / 128) return {0, 0};
    const int count = min(128, min(end - logical * 128, params.seqlen_k - physical * 128));
    return {physical * p.page_rows, count};
}

// BF16 buffer offsets are relative to the current tile. Rebasing the
// descriptor in 64 bits also works for cache pools larger than 2 GiB.
struct Msa128TileIndices {
    int count;

    __device__ __forceinline__ int operator[](int column) const {
        return column < count ? column : -1;
    }
};

// A logical page is contiguous within one KV head. A 16 x 64 BF16 panel
// takes one MLS request there, versus two gathers for arbitrary token IDs.
template<typename Index>
inline constexpr int msa128_panel_requests = std::is_pointer_v<Index> ? 2 : 1;

// Four lanes cover a token. In a paged tile the descriptor is already
// rebased and the whole wave uses the same panel start.
template<typename Index>
__device__ __forceinline__ int msa128_panel_row(Index ids, int start) {
    if constexpr (std::is_pointer_v<Index>) {
        return msa128_nonneg_index(ids[start + (threadIdx.x % 64) / 4]);
    } else {
        return start;
    }
}

template<bool Key, bool Indexed, typename Element, typename Index>
__device__ __forceinline__ void msa128_load_panel(
        Element* lds, vec4_uint src, int slot, int half, int stride,
        Index ids, int start, int head_stride = 0) {
    static_assert(sizeof(Element) == 2);
    constexpr int panel_bytes = 16 * 64 * sizeof(Element);
    if constexpr (std::is_pointer_v<Index>) {
        const int tid = threadIdx.x % 64;
        const int lane_dword = Key ? ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16 : tid % 4 * 4;
        const int voff = lane_dword + head_stride * int(sizeof(Element)) / 4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int off = __builtin_amdgcn_readfirstlane(
                slot * (panel_bytes / 4) + h * (panel_bytes / 8));
            msa128_load_kv<Indexed>(lds, src, off, half * 32 + h * 16, voff, start, stride);
        }
    } else {
        // Empty tiles are skipped by the caller. Redirect a fully masked
        // panel to the first live row, without reading beyond the tile.
        const int valid = min(16, ids.count - start);
        const int first = valid > 0 ? start : 0;
        const uint64_t base = (uint64_t(src[1]) << 32) | src[0];
        const uint64_t ptr = base + (uint64_t(first) * stride + half * 64) * sizeof(Element);
        src[0] = uint32_t(ptr);
        src[1] = uint32_t(VA_LIMIT_BITS(ptr) >> 32);
        src[2] = stride;
        src[3] = ((16 - max(1, valid)) << 8) | 0x10000;  // Row filter and cache swizzle.
        inline_matrix_load_64x16_b16_lds_trans<0, 1, Key>(lds, src, slot * panel_bytes, 0);
    }
}

template<int BlockN>
__device__ __forceinline__ Msa128Page msa128_page_tile(Msa128Page lane, int tile) {
    const int slot = tile / (128 / BlockN);
    const int offset = tile * BlockN % 128;
    const int base = __builtin_amdgcn_readlane(lane.base, slot);
    const int count = __builtin_amdgcn_readlane(lane.count, slot);
    return {base + offset, count - offset};
}

// Four consecutive lanes own a page. Each supplies one 32-token MLS group
// in the same register format as the legacy scan of the expanded indices.
__device__ __forceinline__ void msa128_page_group(
        const Msa128PageParams& params, const int* ids, int batch, int query,
        int first_group, int last_group, int& idx0, int& count) {
    const int g = first_group + (threadIdx.x & 63);
    const auto page = msa128_lookup_page(params, ids, g < last_group ? g / 4 : 16, batch, query);
    const int offset = (g & 3) * 32;
    count = min(32, max(0, page.count - offset));
    idx0 = count ? page.base + offset : 0;
}

}  // namespace flash
