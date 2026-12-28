#pragma once

#include <hip/hip_runtime.h>

#if defined(__gfx938__)
#include <hute/arch/synchronization.hpp>
#endif

#include "msa2_stage3_launch.h"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

// gfx938 s_waitcnt encodings. Leave the export counter unconstrained.
constexpr int kWaitTileLoads = 0x70;  // vmcnt(0) lgkmcnt(0)
constexpr int kWaitLdsReads = 0xc07f;  // lgkmcnt(0)

constexpr int kThreads = 256;
constexpr int kWave = 64;
constexpr int kMmacM = 16;
constexpr int kMmacN = 16;
constexpr int kMmacK = 32;
constexpr int kPack = 8;
constexpr int kBlocksPerTile = kTileTokens / kBlockTokens;
constexpr int kBlocksPerPage = kPageTokens / kBlockTokens;
constexpr uint32_t kFullTileMask = (1u << kBlocksPerTile) - 1;

constexpr int kWaves = kThreads / kWave;
constexpr int kGroups = kBlocksPerTile / 2;
constexpr int kPanels = kQkDim / 64;
constexpr int kValuePanels = kVDim / 64;
constexpr int kQFragments = kQkDim / kMmacK;
constexpr int kVFragments = kVDim / kMmacN;
constexpr int kValuePairs = kVFragments / 2;

static_assert(kWaves == kGroups && kGroups == 4 && kHeads == kWaves * 2 * kMmacM);
static_assert(kPanels == 4 && kValuePanels == 3 && kVOffset == 64);
static_assert(kTopK == 2 * kWave && kBlockTokens == kMmacN && kMmacK == 32);
static_assert(kBlocksPerTile == 8 && kValuePairs == 6);

using Words = uint32_t __attribute__((ext_vector_type(4)));
using Pair = uint32_t __attribute__((ext_vector_type(2)));
using Fragment = int8_t __attribute__((ext_vector_type(kPack)));
using Accum = float __attribute__((ext_vector_type(4)));

struct Row {
    int request;
    int position;
    int length;
    int flat_start;
};

struct alignas(256) Panel {
    Words data[kBlockTokens][4];
};
static_assert(sizeof(Panel) == 1024);

struct Block {
    // Packed BlockMap entries hold a physical block number. After
    // broadcast, and in every other layout, base is a uint64_t offset.
    int64_t base;
    int count;
};

template<bool Packed, bool TryVerify>
__device__ __forceinline__ Row query_row(const AttentionParams& p, int row) {
    const int valid = p.lengths[row];
    // Validate the one-query mapping on device. Equal row and batch
    // counts can also describe a ragged batch with empty requests.
    if (!Packed && p.rows == p.batch && !p.kv_indptr) {
        const int a = p.cu_q[row], b = p.cu_q[row + 1];
        const int len = p.seq_lens[row];
        if (valid <= 0 || valid > kTopK) return {0, -1, 0, 0};
        if (a == row && b == row + 1 && len > 0)
            return {row, len - 1, valid, 0};
    }
    // A Verify8 grid can be replayed with a ragged batch. Check both
    // endpoints before skipping the search, even on the specialized grid.
    if (TryVerify && !p.kv_indptr && p.rows == 8LL * p.batch) {
        const int req = row / 8;
        const int a = p.cu_q[req], b = p.cu_q[req + 1];
        const int len = p.seq_lens[req];
        if (valid <= 0 || valid > kTopK) return {0, -1, 0, 0};
        if (a == 8 * req && b == 8 * req + 8 && len >= 8)
            return {req, len - (b - row), valid, 0};
    }
    if (valid <= 0 || valid > kTopK) return {0, -1, 0, 0};
    int request = 0;
    int end = p.batch;
    while (request + 1 < end) {
        const int mid = request + (end - request) / 2;
        if (p.cu_q[mid] <= row) request = mid;
        else end = mid;
    }
    const int first = p.cu_q[request];
    const int last = p.cu_q[request + 1];
    const int len = p.seq_lens[request];
    if (first < 0 || first > row || row >= last || last > p.rows || len < last - first)
        return {request, -1, 0, 0};

    int flat_start = 0;
    if (!Packed && p.kv_indptr) {
        flat_start = p.kv_indptr[request];
        const int flat_end = p.kv_indptr[request + 1];
        if (flat_start < 0 || flat_end < flat_start || flat_end > p.kv_size || len > flat_end - flat_start)
            return {request, -1, 0, 0};
    }
    return {request, len - (last - row), valid, flat_start};
}

// Return the block location and the unmasked token count.
// Split kernels and BM128 prefill resolve page IDs before entering this helper.
template<bool Preloaded = false, bool Packed = false>
__device__ __forceinline__ Block resolve_block(
    const AttentionParams& p, const Row& row, const int* indices, int slot, int id = -1, int page = -1) {
    if (slot >= row.length) return {};
    if constexpr (Preloaded) {
        // Active positions are nonnegative, so one unsigned check also rejects negative IDs.
        if (static_cast<uint32_t>(id) > static_cast<uint32_t>(row.position) / kBlockTokens) return {};
    } else {
        id = indices[slot];
        if (id < 0 || id > row.position / kBlockTokens) return {};
    }
    const int token = id * kBlockTokens;
    const int count = min(kBlockTokens, row.position - token + 1);
    if (Packed || p.page_table) {
        if constexpr (!Preloaded) {
            const int logical = id / kBlocksPerPage;
            page = logical < p.page_width ? p.page_table[row.request * p.page_width + logical] : -1;
        }
        if (page < 0 || page >= p.kv_size) return {};
        // Packed pages have exactly eight physical blocks with no gaps.
        if constexpr (Packed)
            return {static_cast<uint32_t>(page) * kBlocksPerPage + (id % kBlocksPerPage), count};
        // The host checks that page_stride is a positive multiple of 16.
        const uint64_t stride = p.page_stride;
        const int64_t page_base = static_cast<uint32_t>(page) * (stride / kPack);
        return {page_base + (id % kBlocksPerPage) * kBlockTokens * (kQkDim / kPack), count};
    }
    return {(static_cast<int64_t>(row.flat_start) + token) * (kQkDim / kPack), count};
}

// Flip lane bit 4 within each wave32 half.
__device__ __forceinline__ float swap_16(float x) {
    constexpr int mode = (16 << 10) | 0x1f;
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), mode));
}

// Exchange between wave32 halves. Single-split attention can use the
// fixed lane address directly. Preserve the split reduction for FP32
// partials, including its FMA rounding.
template<bool Split, int Mask = 32>
__device__ __forceinline__ float swap_half(float x) {
    if constexpr (Split) return __shfl_xor(x, Mask, kWave);
    const int peer = (threadIdx.x % kWave) ^ Mask;
    return __uint_as_float(__builtin_amdgcn_ds_bpermute(peer * 4, __float_as_uint(x)));
}

__device__ __forceinline__ int pack4(Accum values, float scale) {
    // Pair the P multiplications after the FP32 denominator reduction.
    using FloatPair = float __attribute__((ext_vector_type(2)));
    const FloatPair scales{scale, scale};
    const auto lo = __builtin_hcu_pk_mul_f32(values.lo, scales);
    const auto hi = __builtin_hcu_pk_mul_f32(values.hi, scales);
    int word = __builtin_hcu_cvt_pk_fp8_f32(lo[0], lo[1], 0, false);
    return __builtin_hcu_cvt_pk_fp8_f32(hi[0], hi[1], word, true);
}

// A single split needs two block slots per lane. With multiple splits,
// the local tiles fit in one slot per lane and the two halves alias.
struct BlockMap {
    Block lo, hi;
    uint64_t lo_full, hi_full;

    // An aligned group of eight slots never crosses the lo/hi boundary.
    // Skip the count broadcast for a known full tile or an offset-only
    // lookup. Partial tiles still need the real count before loading data.
    __device__ __forceinline__ Block get(int first, int offset = 0, bool skip_count = false) const {
        const Block b = first < kWave ? lo : hi;
        const int lane = (first & (kWave - 1)) + offset;
        const uint32_t low = __builtin_amdgcn_readlane(static_cast<uint32_t>(b.base), lane);
        const uint32_t high = __builtin_amdgcn_readlane(static_cast<uint32_t>(b.base >> 32), lane);
        const int count = skip_count ? kBlockTokens : __builtin_amdgcn_readlane(b.count, lane);
        return {(static_cast<int64_t>(high) << 32) | low, count};
    }

    template<bool Packed>
    __device__ __forceinline__ int64_t base(int first, int offset) const {
        if constexpr (Packed) {
            // Contiguous pages: one lane broadcast per 4 KiB block. Widen
            // before reconstructing the offset, including past 4 GiB.
            constexpr int units = kBlockTokens * kQkDim / kPack;
            const auto b = first < kWave ? lo : hi;
            const int lane = (first & (kWave - 1)) + offset;
            const auto block = static_cast<uint32_t>(b.base);
            const uint32_t physical = __builtin_amdgcn_readlane(block, lane);
            return static_cast<int64_t>(physical) * units;
        }
        return get(first, offset, true).base;
    }

    __device__ __forceinline__ int count(int first, int offset = 0) const {
        return get(first, offset).count;
    }

    __device__ __forceinline__ uint32_t full_mask(int first) const {
        const uint64_t mask = first < kWave ? lo_full : hi_full;
        return (mask >> (first & (kWave - 1))) & kFullTileMask;
    }

    __device__ __forceinline__ bool empty(int first) const {
        const int count = first < kWave ? lo.count : hi.count;
        return ((__ballot(count > 0) >> (first & (kWave - 1))) & kFullTileMask) == 0;
    }
};

__device__ __forceinline__ int tile_index(int step, int steps, bool tail_first) {
    return tail_first ? (step == 0 ? steps - 1 : step - 1) : step;
}

// Resolve the two halves of a single-split row. Packed is selected
// only for contiguous paged KV and aligned Q/KV in long prefill.
template<bool Paired, bool Compact, bool Packed>
__device__ __forceinline__ BlockMap resolve_row_blocks(
    const AttentionParams& p, const Row& row, const int* indices, int lane, const auto& issue_query) {
    if constexpr (Paired) {
        // Pair both ID loads, then both page lookups. The row is nonempty,
        // so inactive lanes can safely alias slot zero until resolve_block
        // discards them. Keep the page loads independent of token counts.
        int lo_id = indices[lane < row.length ? lane : 0];
        int hi_id = indices[lane + kWave < row.length ? lane + kWave : 0];
        if constexpr (!Compact) asm("" : "+v"(lo_id), "+v"(hi_id));
        int lo_page = -1, hi_page = -1;
        if (Packed || (p.page_table && p.page_width > 0)) {
            const int* pages = p.page_table + row.request * p.page_width;
            const auto lookup = [&](int id) {
                const uint32_t logical = static_cast<uint32_t>(id) / kBlocksPerPage;
                return logical < p.page_width ? pages[logical] : -1;
            };
            if constexpr (Compact) {
                // Keep the page base calculation ahead of the shared
                // wait for both IDs and the second Q group.
                asm volatile("" :: "s"(pages));
                issue_query();
            }
            lo_page = lookup(lo_id);
            hi_page = lookup(hi_id);
        } else if constexpr (Compact) {
            issue_query();
        }
        const Block lo = resolve_block<true, Packed>(p, row, indices, lane, lo_id, lo_page);
        const Block hi = resolve_block<true, Packed>(p, row, indices, lane + kWave, hi_id, hi_page);
        return {lo, hi, __ballot(lo.count == kBlockTokens), __ballot(hi.count == kBlockTokens)};
    } else {
        const Block lo = resolve_block(p, row, indices, lane);
        const Block hi = resolve_block(p, row, indices, lane + kWave);
        return {lo, hi, __ballot(lo.count == kBlockTokens), __ballot(hi.count == kBlockTokens)};
    }
}

__device__ __forceinline__ Words mls_descriptor(const uint64_t* src, int count) {
    const auto ptr = reinterpret_cast<uintptr_t>(src) & 0xffffffffffffULL;
    return {static_cast<uint32_t>(ptr), static_cast<uint32_t>(ptr >> 32),
            kQkDim, static_cast<uint32_t>(kBlockTokens - count) << 8};
}

__device__ __forceinline__ uint32_t mls_address(const Panel* dst) {
    using LdsPtr = __attribute__((address_space(3))) const Panel*;
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>((LdsPtr)dst)) | 0x80000000u;
}

// An aligned N16 x D64 panel is 1 KiB. Load one or two adjacent panels
// per MLS. m_ab=1 and no interleave select the format shared by K and V.
template<int Count>
__device__ __forceinline__ void load_panels(
    const uint64_t* src, int count, int d, Panel* dst, int lane) {
    static_assert(Count == 1 || Count == 2);
    if (count > 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const Words desc = mls_descriptor(src + d * 8, count);
        const auto addr = mls_address(dst);
        // A VGPR-to-SGPR transfer feeding MLS needs five wait states.
        if constexpr (Count == 2) {
            asm volatile("s_nop 4\n\t"
                         "matrix_load_128x16_b8 %0, %1, moffset:0 t lds"
                         :: "s"(desc), "s"(addr) : "memory");
        } else {
            asm volatile("s_nop 4\n\t"
                         "matrix_load_64x16_b8 %0, %1, moffset:0 t lds"
                         :: "s"(desc), "s"(addr) : "memory");
        }
    } else {
        // Mirror the MLS layout for 8-byte aligned views and empty slots.
        // Empty slots must not issue an MLS or dereference the cache.
        const int row = lane / 4;
        const int col = lane % 4;
        #pragma unroll
        for (int i = 0; i < Count; ++i) {
            Words value{};
            if (row < count)
                __builtin_memcpy(&value, src + row * (kQkDim / kPack) + (d + i) * 8 + col * 2, sizeof(value));
            dst[i].data[row][(col + row / 2) & 3] = value;
        }
    }
}

// Two N16 blocks A and B occupy eight slots, A0 A1 B0 B1 A2 A3 B2 B3.
// Each digit is the D64 panel index in a D256 row.
__device__ __forceinline__ int block_slot(int n) {
    return (n / 2) * 8 + (n % 2) * 2;
}

// Both parts of an aligned block share a descriptor and its hazard delay.
// The R bit applies moffset along D. Compact phase 2 starts at D64.
template<bool Suffix>
__device__ __forceinline__ void load_pair(
    const uint64_t* src, int count, Panel* first, Panel* second, int lane) {
    if (count > 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const Words desc = mls_descriptor(src, count);
        const auto a = mls_address(first);
        const auto b = mls_address(second);
        if constexpr (Suffix) {
            asm volatile("s_nop 4\n\t"
                         "matrix_load_64x16_b8 %0, %1, moffset:64 t r lds\n\t"
                         "matrix_load_128x16_b8 %0, %2, moffset:128 t r lds"
                         :: "s"(desc), "s"(a), "s"(b) : "memory");
        } else {
            asm volatile("s_nop 4\n\t"
                         "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"
                         "matrix_load_128x16_b8 %0, %2, moffset:128 t r lds"
                         :: "s"(desc), "s"(a), "s"(b) : "memory");
        }
    } else {
        load_panels<Suffix ? 1 : 2>(src, count, Suffix ? 1 : 0, first, lane);
        load_panels<2>(src, count, 2, second, lane);
    }
}

__device__ __forceinline__ void load_block(const uint64_t* src, int count, Panel* tile, int n, int lane) {
    Panel* dst = tile + block_slot(n);
    load_pair<false>(src, count, dst, dst + 4, lane);
}

// The ballot must cover all eight blocks. Flat token offsets and
// checked page strides preserve the alignment of the KV base.
__device__ __forceinline__ bool full_mls_tile(const uint64_t* kv, bool full) {
    return full && (reinterpret_cast<uintptr_t>(kv) & 15) == 0;
}

// The host (packed path) or full_mls_tile has validated the alignment.
__device__ __forceinline__ const uint64_t* aligned_mls_ptr(const uint64_t* src) {
    return static_cast<const uint64_t*>(__builtin_assume_aligned(src, 16));
}

// Each wave loads two adjacent N16 blocks in the full layout.
template<bool Prefetch, bool Packed = false>
__device__ __forceinline__ void load_kv_tile(
    const uint64_t* kv, Panel* tile, const BlockMap& blocks, int first, bool full,
    int wave, int lane, bool reuse = false) {
    const int a = 2 * wave;
    const int b = a + 1;
    if constexpr (Packed) {
        const auto* lhs = aligned_mls_ptr(kv + blocks.base<true>(first, a));
        const auto* rhs = aligned_mls_ptr(kv + blocks.base<true>(first, b));
        // Finish both address broadcasts before synchronizing LDS reuse.
        asm volatile("" :: "s"(lhs), "s"(rhs));
        if (reuse) __syncthreads();
        load_block(lhs, full ? kBlockTokens : blocks.count(first, a), tile, a, lane);
        load_block(rhs, full ? kBlockTokens : blocks.count(first, b), tile, b, lane);
        return;
    }
    const Block lo = blocks.get(first, a, full);
    const Block hi = blocks.get(first, b, full);
    // Address broadcasts can overlap outstanding V reads. The first
    // write to a reused tile must wait for readers in all four waves.
    if (reuse) __syncthreads();
    if (Prefetch && full_mls_tile(kv, full)) {
        const auto* lhs = aligned_mls_ptr(kv + lo.base);
        const auto* rhs = aligned_mls_ptr(kv + hi.base);
        load_block(lhs, kBlockTokens, tile, a, lane);
        load_block(rhs, kBlockTokens, tile, b, lane);
        return;
    }
    load_block(kv + lo.base, lo.count, tile, a, lane);
    load_block(kv + hi.base, hi.count, tile, b, lane);
}

// Compact phase 1 needs only D0..63 of the second N16 per wave.
// Return that block for the remaining D64..255 in phase 2.
template<bool Packed>
__device__ __forceinline__ Block load_compact_tile(
    const uint64_t* kv, Panel* tile, const BlockMap& blocks, int first, bool full,
    int wave, int lane, bool reuse) {
    const bool direct = Packed ? full : full_mls_tile(kv, full);
    const int64_t lo_base = blocks.base<Packed>(first, wave);
    Block hi{blocks.base<Packed>(first, wave + kWaves), kBlockTokens};
    const auto* lhs = kv + lo_base;
    const auto* rhs = kv + hi.base;
    // Keep both addresses ahead of the LDS reuse wait.
    asm volatile("" :: "s"(lhs), "s"(rhs));
    // All waves must finish reading V before MLS can overwrite it.
    if (reuse) __syncthreads();
    if (direct) {
        load_block(aligned_mls_ptr(lhs), kBlockTokens, tile, wave, lane);
        load_panels<1>(aligned_mls_ptr(rhs), kBlockTokens, 0, tile + 16 + wave, lane);
    } else {
        const int count = blocks.count(first, wave);
        hi.count = blocks.count(first, wave + kWaves);
        load_block(Packed ? aligned_mls_ptr(lhs) : lhs, count, tile, wave, lane);
        load_panels<1>(Packed ? aligned_mls_ptr(rhs) : rhs, hi.count, 0, tile + 16 + wave, lane);
    }
    return hi;
}

__device__ __forceinline__ void wait_tile_loads() {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
}

// Cross-wave use of MLS or fallback LDS writes needs both completion
// of the local loads and a CTA rendezvous before reading the tile.
template<bool FoldWait = false>
__device__ __forceinline__ void wait_kv_tile() {
    if constexpr (FoldWait) {
        // Expose vmcnt(0) lgkmcnt(0) to AICC at the first compact
        // handoff. It can then fold the fallback LDS wait into this one.
        __builtin_amdgcn_s_waitcnt(kWaitTileLoads);
    } else {
        wait_tile_loads();
    }
    __syncthreads();
}

// BM128 Q and single-split BM64 K read all four panels of an N16 block.
__device__ __forceinline__ void read_full_k(const Panel* src, Words (&data)[kPanels]) {
    const auto addr = mls_address(src);
    // A full N16 block skips the adjacent block at slots 2 and 3.
    asm volatile(
        "s_mov_b32 m0, %4\n\t"
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, m0 offset:0    element:1 row:3 col:1 alt:0\n\t"
        "ds_read_matrix_trans_format %1, m0 offset:1024 element:1 row:3 col:1 alt:0\n\t"
        "ds_read_matrix_trans_format %2, m0 offset:4096 element:1 row:3 col:1 alt:0\n\t"
        "ds_read_matrix_trans_format %3, m0 offset:5120 element:1 row:3 col:1 alt:0"
        : "=v"(data[0]), "=v"(data[1]), "=v"(data[2]), "=v"(data[3])
        : "s"(addr) : "m0", "memory");
}

template<int Pending>
__device__ __forceinline__ void wait_k(Words (&data)[kPanels]) {
    asm volatile("s_waitcnt lgkmcnt(%4)" : "+v"(data[0]), "+v"(data[1]), "+v"(data[2]), "+v"(data[3])
                 : "n"(Pending) : "memory");
}

template<int Half>
__device__ __forceinline__ Fragment fragment(Words v) {
    return __builtin_bit_cast(Fragment, Pair{v[Half * 2], v[Half * 2 + 1]});
}

template<int HeadGroups>
using Query = Fragment[HeadGroups][kQFragments];
template<int HeadGroups>
using Scores = Accum[HeadGroups][kBlocksPerTile];

__device__ __forceinline__ void unpack_query(
    const Words (&data)[kPanels], Fragment (&head)[kQFragments]) {
    #pragma unroll
    for (int d = 0; d < kPanels; ++d) {
        head[2 * d] = fragment<0>(data[d]);
        head[2 * d + 1] = fragment<1>(data[d]);
    }
}

__device__ __forceinline__ void read_query_block(const Panel* src, Fragment (&head)[kQFragments]) {
    Words data[kPanels];
    read_full_k(src, data);
    wait_k<0>(data);
    unpack_query(data, head);
}

template<int HeadGroups>
__device__ __forceinline__ void load_query(
    const uint64_t* q, Panel* tile, int wave, int lane, Query<HeadGroups>& query) {
    #pragma unroll
    for (int i = 0; i < HeadGroups; ++i) {
        const int head = (wave * HeadGroups + i) * kMmacM;
        load_block(q + head * (kQkDim / kPack), kMmacM, tile, 2 * wave + i, lane);
    }
    wait_tile_loads();
    #pragma unroll
    for (int i = 0; i < HeadGroups; ++i)
        read_query_block(tile + block_slot(2 * wave + i), query[i]);
}

struct KSpan {
    int slot;          // First 1 KiB LDS panel.
    int block;         // First N16 of the N128 tile.
    int d;             // First D64 of this block.
    int width;         // Number of consecutive D64 panels per N16.
};

// Pass the slot sequence by value so each DS byte offset is known
// before loop unrolling. The same full-tile plan also serves BM64/split.
template<int Steps>
struct KPlan {
    KSpan spans[Steps];
    static constexpr int size = Steps;
};

template<int Slot>
__device__ __forceinline__ Words read_k_panel(const Panel* tile) {
    using LdsPtr = __attribute__((address_space(3))) int*;
    const auto data = __builtin_hcu_ds_read_matrix_trans_format_u8(
        (LdsPtr)tile, Slot * sizeof(Panel), 3, 1, 0);
    return __builtin_bit_cast(Words, data);
}

template<KSpan Span, int Count>
__device__ __forceinline__ void read_k_group(const Panel* tile, Words (&data)[Count]) {
    static_assert(Count == 2 || Count == 4);
    data[0] = read_k_panel<Span.slot>(tile);
    data[1] = read_k_panel<Span.slot + 1>(tile);
    if constexpr (Count == 4) {
        constexpr int next = Span.slot + (Span.width == kPanels ? 4 : 2);
        data[2] = read_k_panel<next>(tile);
        data[3] = read_k_panel<next + 1>(tile);
    }
}

template<int Count, int HeadGroups>
__device__ __forceinline__ void accumulate_qk(
    const Query<HeadGroups>& query, Scores<HeadGroups>& scores, const Words (&key)[Count], KSpan span) {
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        const int n = span.block + j / span.width;
        const int d = span.d + j % span.width;
        #pragma unroll
        for (int m = 0; m < HeadGroups; ++m) {
            auto& acc = scores[m][n];
            acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                query[m][2 * d], fragment<0>(key[j]), acc, true, false);
            acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                query[m][2 * d + 1], fragment<1>(key[j]), acc, true, false);
        }
    }
}

// BM128 and multi-split kernels keep m0 at the tile base for K and V. Issue
// one group ahead of the MMACs. Bound the live VGPRs with compiler-only
// scheduling barriers. For the compact prefix, use the last prefetch
// slot for V before the final K group is consumed.
template<auto Plan, int I, int Count, int HeadGroups>
__device__ __forceinline__ void qk_step(
    const Panel* tile, const Query<HeadGroups>& query, Scores<HeadGroups>& scores, Words (&regs)[2][Count],
    const auto& before_last) {
    if constexpr (I + 1 < Plan.size) {
        read_k_group<Plan.spans[I + 1]>(tile, regs[(I + 1) % 2]);
        __builtin_amdgcn_sched_barrier(0);
    } else {
        before_last();
    }
    // Compact suffix: AICC can start the first and last pairs one panel
    // at a time. Bind the middle pairs so one lgkmcnt(2) feeds eight
    // MMACs while the following two reads remain in flight.
    if constexpr (Count == 2 && I > 0 && I + 1 < Plan.size) {
        auto& k = regs[I % 2];
        asm volatile("" :: "v"(k[0]), "v"(k[1]));
    }
    accumulate_qk(query, scores, regs[I % 2], Plan.spans[I]);
    if constexpr (I + 1 < Plan.size) {
        __builtin_amdgcn_sched_barrier(0);
        qk_step<Plan, I + 1>(tile, query, scores, regs, before_last);
    }
}

template<int Count, auto Plan, int HeadGroups>
__device__ __forceinline__ void qk_pipeline(
    const Panel* tile, const Query<HeadGroups>& query, Scores<HeadGroups>& scores,
    const auto& before_last) {
    Words regs[2][Count];
    read_k_group<Plan.spans[0]>(tile, regs[0]);
    qk_step<Plan, 0>(tile, query, scores, regs, before_last);
}

// Single-split BM64 reads one full N16 per step with explicit waits.
template<int Steps, int HeadGroups>
__device__ __forceinline__ void qk_full(
    const Panel* tile, const Query<HeadGroups>& query, Scores<HeadGroups>& scores, const KSpan (&spans)[Steps]) {
    Words regs[2][kPanels];
    read_full_k(tile + spans[0].slot, regs[0]);
    #pragma unroll
    for (int i = 0; i < Steps; ++i) {
        auto& key = regs[i % 2];
        if (i + 1 < Steps) {
            read_full_k(tile + spans[i + 1].slot, regs[(i + 1) % 2]);
            wait_k<kPanels>(key);
        } else {
            wait_k<0>(key);
        }
        accumulate_qk(query, scores, key, spans[i]);
    }
}

template<bool Compact, int HeadGroups>
__device__ __forceinline__ void mask_scores(
    const BlockMap& blocks, int first, int octet, uint32_t full_mask, Scores<HeadGroups>& scores) {
    #pragma unroll
    for (int n = 0; n < kBlocksPerTile; ++n) {
        // Most causal tails have just one short block. Skip the count
        // broadcast and all four comparisons on each complete block.
        if (full_mask & (1u << n)) continue;
        const int count = blocks.count(first + n);
        if constexpr (Compact) {
            // Mask four columns together to keep the compact loop small
            // enough for AICC to peel the first tile.
            using Columns = int __attribute__((ext_vector_type(4)));
            const Columns masked = (Columns{0, 1, 2, 3} + octet * 4) >= count;
            #pragma unroll
            for (int m = 0; m < HeadGroups; ++m) scores[m][n] = masked ? -INFINITY : scores[m][n];
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (octet * 4 + j >= count) {
                    #pragma unroll
                    for (int m = 0; m < HeadGroups; ++m) scores[m][n][j] = -INFINITY;
                }
            }
        }
    }
}

template<bool Split, bool Compact>
__device__ __forceinline__ float score_max(const Accum (&scores)[kBlocksPerTile]) {
    float tile_max = -INFINITY;
    #pragma unroll
    for (int n = 0; n < kBlocksPerTile; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) tile_max = fmaxf(tile_max, scores[n][j]);
    }
    if constexpr (Compact) {
        // Fetch all three peers independently. This only changes the
        // maximum reduction. Keep the original FP32 sum order below.
        const float peer32 = swap_half<false>(tile_max);
        const float peer48 = swap_half<false, 48>(tile_max);
        const float peer16 = swap_16(tile_max);
        return fmaxf(fmaxf(fmaxf(tile_max, peer16), peer32), peer48);
    } else {
        tile_max = fmaxf(tile_max, swap_16(tile_max));
        return fmaxf(tile_max, swap_half<Split>(tile_max));
    }
}

// The four heads in a transposed PV accumulator have different softmax scales.
__device__ __forceinline__ Accum head_scales(float scale, int first) {
    Accum factors;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        factors[j] = __uint_as_float(__builtin_amdgcn_ds_bpermute((first + j) * 4, __float_as_uint(scale)));
    return factors;
}

template<bool Split, bool OverlapRescale, bool Initial = false>
__device__ __forceinline__ void softmax(
    float tile_max, float alpha, float p_scale,
    Accum (&scores)[kBlocksPerTile], Accum (&numerator)[kVFragments],
    float& maximum, float& denominator, Fragment (&prob)[kGroups]) {
    // The first live tile has no previous state to rescale.
    static_assert(!Initial || Split);
    const float next_max = Initial ? tile_max : fmaxf(maximum, tile_max);
    const float rescale = exp2f((maximum - next_max) * alpha);
    // Keep the bias in a VGPR so AICC packs adjacent subtractions into
    // v_pk_add_f32. Scaling still follows the subtraction and precedes exp2.
    float bias = -next_max;
    asm("" : "+v"(bias));
    float local_sum = 0.0f;
    #pragma unroll
    for (int n = 0; n < kBlocksPerTile; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float weight = exp2f((scores[n][j] + bias) * alpha);
            local_sum += weight;
            scores[n][j] = weight;
        }
    }
    // The compact wave's second head group has less independent
    // work before PV. Rescale D0..127 while its first exchange is
    // in flight. Preserve the FP32 sum order across all four lanes.
    static_assert(!OverlapRescale || !Split);
    constexpr int early = OverlapRescale ? 128 / kMmacN : 0;
    const float neighbor = swap_16(local_sum);
    if constexpr (OverlapRescale) {
        #pragma unroll
        for (int panel = 0; panel < early; ++panel) numerator[panel] *= rescale;
        __builtin_amdgcn_sched_barrier(0);
    }
    local_sum += neighbor;
    const float peer_sum = swap_half<Split>(local_sum);
    if constexpr (Initial) {
        denominator = local_sum + peer_sum;
    } else if constexpr (Split) {
        denominator = denominator * rescale + (local_sum + peer_sum);
    } else {
        // Match the original single-split ISA. Fast-math can otherwise
        // change the sum order when changing BM or peeling a tile.
        denominator = __builtin_fmaf(denominator, rescale, peer_sum) + local_sum;
    }
    maximum = next_max;
    if constexpr (Split && !Initial) {
        // V^T * P^T produces four heads per lane, one per FP32 accumulator.
        const int head = (threadIdx.x % kWave) / kMmacM * 4;
        const Accum factors = head_scales(rescale, head);
        #pragma unroll
        for (int panel = 0; panel < kVFragments; ++panel) numerator[panel] *= factors;
    } else if constexpr (!Initial) {
        #pragma unroll
        for (int panel = early; panel < kVFragments; ++panel) numerator[panel] *= rescale;
    }

    // Pair four tokens from each block16 in the order consumed by PV.
    #pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const auto low = static_cast<uint32_t>(pack4(scores[2 * g], p_scale));
        const auto high = static_cast<uint32_t>(pack4(scores[2 * g + 1], p_scale));
        prob[g] = __builtin_bit_cast(Fragment, Pair{low, high});
    }
}

// Each ALT4 result contains four columns, each with four tokens from one
// N16. Two reads supply the low and high halves of four MMAC operands.
// AICC can place the results directly in even/odd registers.
using VPair = uint32_t __attribute__((ext_vector_type(8)));

template<int First = 0, int Next = 0>
__device__ __forceinline__ VPair read_v_pair(const Panel* lo, const Panel* hi) {
    using LdsPtr = __attribute__((address_space(3))) int*;
    const auto a = __builtin_hcu_ds_read_matrix_format_u8((LdsPtr)lo, First * sizeof(Panel), 3, 1, 2);
    const auto b = __builtin_hcu_ds_read_matrix_format_u8((LdsPtr)hi, Next * sizeof(Panel), 3, 1, 2);
    return {uint32_t(a[0]), uint32_t(b[0]), uint32_t(a[1]), uint32_t(b[1]),
            uint32_t(a[2]), uint32_t(b[2]), uint32_t(a[3]), uint32_t(b[3])};
}

constexpr int kVSlots[kValuePanels] = {1, 4, 5};

// AICC needs immediate offsets before unrolling. Keep m0 at the tile
// base for the entire group, including compact slots reused by phase 2.
template<bool Compact, int Group, int D>
__device__ __forceinline__ VPair read_v_panel(const Panel* tile) {
    constexpr int slots[][kValuePanels] = {{16, 0, 1}, {18, 8, 9}};
    constexpr bool suffix = Compact && Group >= 2;
    constexpr int first = suffix ? slots[Group - 2][D] : Group * 8 + kVSlots[D];
    constexpr int next = first + (suffix && D == 0 ? 1 : 2);
    return read_v_pair<first, next>(tile, tile);
}

using VPanels = VPair[kValuePanels];

// Let the compiler see each ALT4 read before the corresponding use.
template<bool Compact, int Group>
__device__ __forceinline__ void read_v_group(const Panel* tile, VPanels& v) {
    if constexpr (!Compact || Group >= 2)
        v[0] = read_v_panel<Compact, Group, 0>(tile);
    v[1] = read_v_panel<Compact, Group, 1>(tile);
    v[2] = read_v_panel<Compact, Group, 2>(tile);
}

// Group only the reads feeding the next PV. The empty asm keeps
// ALT4 pairs in adjacent VGPRs and does not emit a hardware barrier.
template<bool Saved>
__device__ __forceinline__ void bind_v_group(VPanels& v) {
    if constexpr (Saved) {
        asm volatile("" : "+v"(v[1]), "+v"(v[2]));
    } else {
        asm volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]));
    }
}

template<int HeadGroups>
struct PVGroup {
    VPanels v;
    Fragment p[HeadGroups];
};

// The panel range follows the traversal order, including for reverse PV.
// Splitting a group by output columns preserves the FP32 token order.
template<bool Split, bool Reverse = false, bool SavedFirst = false,
         int FirstPanel = 0, int EndPanel = kValuePanels, int HeadGroups>
__device__ __forceinline__ void accumulate_pv(
    PVGroup<HeadGroups>& group, Accum (&numerator)[HeadGroups][kVFragments]) {
    static_assert(0 <= FirstPanel && FirstPanel < EndPanel && EndPanel <= kValuePanels);
    constexpr int pairs_per_panel = kValuePairs / kValuePanels;
    #pragma unroll
    for (int i = FirstPanel * pairs_per_panel; i < EndPanel * pairs_per_panel; ++i) {
        // Compact early PV already has its first D64 in VGPRs. Use
        // its upper D32 first to keep the ALT4 pairs in place. Bind
        // the remaining reads only after the first eight MMACs.
        // Reversing pending panels changes only the column order.
        if constexpr (SavedFirst) {
            if (i == pairs_per_panel) bind_v_group<true>(group.v);
        }
        const int panel = Reverse ? kValuePanels - 1 - i / 2 : i / 2;
        const int d = panel * 2 + ((i & 1) ^ static_cast<int>(SavedFirst));
        #pragma unroll
        for (int m = 0; m < HeadGroups; ++m) {
            auto& even = numerator[m][2 * d];
            auto& odd = numerator[m][2 * d + 1];
            // Swapping MMAC operands computes (PV)^T for FP32 partials.
            // K and V always use the original MLS layout.
            const Fragment p = group.p[m];
            const auto data = (d & 1) ? group.v[panel].hi : group.v[panel].lo;
            const auto v0 = fragment<0>(data);
            const auto v1 = fragment<1>(data);
            even = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                Split ? v0 : p, Split ? p : v0, even, true, false);
            odd = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                Split ? v1 : p, Split ? p : v1, odd, true, false);
        }
    }
}

template<bool Split>
__device__ __forceinline__ void store_output(
    const AttentionParams& p, int64_t output_head, int octet, float scale, float out_scale,
    const Accum (&numerator)[kVFragments], float maximum, float denominator) {
    // Match the original D32 normalization per column. Fast math may
    // round the two wave halves' running sums differently after an FMA.
    // Select the half by D16, here for BF16 and below for FP32 partials.
    if constexpr (!Split) {
        const int src_lane = threadIdx.x % kMmacM + (octet & 1) * 32;
        denominator = __shfl(denominator, src_lane, kWave);
    }
    const bool live = denominator > 0.0f;
    const float inv = live ? out_scale / denominator : 0.0f;
    auto* lse = Split ? p.partial_lse : p.lse;
    if (lse && octet == 0)
        lse[output_head] = live ? scale * maximum + logf(denominator) : -INFINITY;
    if constexpr (Split) {
        // Each lane owns a 4-head x 4-column patch in each D64 panel.
        // Lanes 0..15 cover the full D64, so FP32 stores are coalesced.
        const int col = threadIdx.x % kMmacM;
        const int head = octet * 4;
        const int src_lane = head + ((col / 4) & 1) * 32;
        const Accum factors = head_scales(inv, src_lane);
        #pragma unroll
        for (int d = 0; d < kValuePanels; ++d) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                Accum values;
                #pragma unroll
                for (int i = 0; i < 4; ++i) values[i] = numerator[d * 4 + i][j] * factors[j];
                const int64_t offset = (output_head - col + head + j) * kVDim + d * 64 + col * 4;
                __builtin_memcpy(p.partial_o + offset, &values, sizeof(values));
            }
        }
    } else {
        #pragma unroll
        for (int d = 0; d < kValuePairs; ++d) {
            const int64_t offset = output_head * kVDim + ((d / 2) * 64 + octet * 16 + (d % 2) * 8);
            Words packed;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int panel = (d / 2) * 4 + (j % 2) * 2;
                const int element = (d % 2) * 2 + j / 2;
                const float x = numerator[panel][element] * inv;
                const float y = numerator[panel + 1][element] * inv;
                const auto pair = __builtin_hcu_cvt_pk_bf16_f32(0, x, 0, y, 0);
                packed[j] = __builtin_bit_cast(uint32_t, pair);
            }
            __builtin_memcpy(p.out + offset, &packed, sizeof(packed));
        }
    }
}

#endif  // __gfx938__

}  // namespace
}  // namespace msa2_stage3
