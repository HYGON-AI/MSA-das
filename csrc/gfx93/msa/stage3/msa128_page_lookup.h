#pragma once

#include "api/msa128.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/flash.h"

namespace flash {

// The token-index kernels retain their original argument type. Only the
// page variants read these extra fields.
struct Msa128PageParams : Flash_fwd_mla_params_dsa {
    msa128::stage3::PageMap pages;
};

template<typename Params>
inline constexpr bool msa128_page_input = std::is_same_v<Params, Msa128PageParams>;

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
