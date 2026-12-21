#include <hip/hip_runtime.h>

#include "../common/msa2_stage3_launch.h"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

constexpr int kThreads = 256;
constexpr int kWave = 64;
constexpr int kMmacM = 16;
constexpr int kMmacN = 16;
constexpr int kMmacK = 32;
constexpr int kPack = 8;
constexpr int kBlocksPerTile = kTileTokens / kBlockTokens;
constexpr int kBlocksPerPage = kPageTokens / kBlockTokens;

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
    int64_t base;  // Offset in uint64_t units.
    int count;
};

__device__ __forceinline__ Row query_row(const AttentionParams& p, int row) {
    const int valid = p.lengths[row];
    // Validate the one-query mapping on device. Equal row and batch
    // counts can also describe a ragged batch with empty requests.
    if (p.rows == p.batch && !p.kv_indptr) {
        const int a = p.cu_q[row], b = p.cu_q[row + 1];
        const int len = p.seq_lens[row];
        if (valid <= 0 || valid > kTopK) return {0, -1, 0, 0};
        if (a == row && b == row + 1 && len > 0)
            return {row, len - 1, valid, 0};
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
    if (p.kv_indptr) {
        flat_start = p.kv_indptr[request];
        const int flat_end = p.kv_indptr[request + 1];
        if (flat_start < 0 || flat_end < flat_start || flat_end > p.kv_size || len > flat_end - flat_start)
            return {request, -1, 0, 0};
    }
    return {request, len - (last - row), valid, flat_start};
}

// Return the base offset in uint64_t units and the unmasked token count.
// Split kernels and BM128 prefill resolve page IDs before entering this helper.
template<bool Preloaded = false>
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
    if (p.page_table) {
        if constexpr (!Preloaded) {
            const int logical = id / kBlocksPerPage;
            page = logical < p.page_width ? p.page_table[row.request * p.page_width + logical] : -1;
        }
        if (page < 0 || page >= p.kv_size) return {};
        // The host checks that page_stride is a positive multiple of 16.
        const int64_t page_base = static_cast<uint32_t>(page) * (static_cast<uint64_t>(p.page_stride) / kPack);
        return {page_base + (id % kBlocksPerPage) * kBlockTokens * (kQkDim / kPack), count};
    }
    return {(static_cast<int64_t>(row.flat_start) + token) * (kQkDim / kPack), count};
}

// Bitmask mode preserves the low five lane bits and flips bit 4 within
// each wave32 half. The second reduction step crosses the two halves.
__device__ __forceinline__ float swap_16(float x) {
    constexpr int mode = (16 << 10) | 0x1f;
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), mode));
}

__device__ __forceinline__ float wave_head_max(float x) {
    x = fmaxf(x, swap_16(x));
    return fmaxf(x, __shfl_xor(x, 32, kWave));
}

__device__ __forceinline__ float wave_head_sum(float x) {
    x += swap_16(x);
    return x + __shfl_xor(x, 32, kWave);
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

// A single split needs two block slots per lane. With 2/4/8 splits,
// the local tiles fit in one slot per lane and the two halves alias.
struct BlockMap {
    Block lo, hi;
    uint64_t lo_full, hi_full;

    // An aligned group of eight slots never crosses the lo/hi boundary.
    // Both loads can share the selection and skip count broadcasts
    // when the ballot already proves that all eight blocks are full.
    __device__ __forceinline__ Block get(int first, int offset = 0, bool tile_full = false) const {
        const Block b = first < kWave ? lo : hi;
        const int lane = (first & (kWave - 1)) + offset;
        const uint32_t low = __builtin_amdgcn_readlane(static_cast<uint32_t>(b.base), lane);
        const uint32_t high = __builtin_amdgcn_readlane(static_cast<uint32_t>(b.base >> 32), lane);
        const int count = tile_full ? kBlockTokens : __builtin_amdgcn_readlane(b.count, lane);
        return {(static_cast<int64_t>(high) << 32) | low, count};
    }

    __device__ __forceinline__ bool full(int first) const {
        const uint64_t mask = first < kWave ? lo_full : hi_full;
        return ((mask >> (first & (kWave - 1))) & 0xff) == 0xff;
    }

    __device__ __forceinline__ bool empty(int first) const {
        const int count = first < kWave ? lo.count : hi.count;
        return ((__ballot(count > 0) >> (first & (kWave - 1))) & 0xff) == 0;
    }
};

__device__ __forceinline__ int tile_index(int step, int steps, bool tail_first) {
    return tail_first ? (step == 0 ? steps - 1 : step - 1) : step;
}

template<bool Split, bool Paired>
__device__ __forceinline__ BlockMap resolve_blocks(
    const AttentionParams& p, const Row& row, const int* indices, int lane,
    int begin, int end, int steps, bool tail_first, int forecast) {
    if constexpr (Split) {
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
    } else if constexpr (Paired) {
        // Pair both ID loads, then both page lookups. The row is nonempty,
        // so inactive lanes can safely alias slot zero until resolve_block
        // discards them. Keep the page loads independent of token counts.
        int lo_id = indices[lane < row.length ? lane : 0];
        int hi_id = indices[lane + kWave < row.length ? lane + kWave : 0];
        asm("" : "+v"(lo_id), "+v"(hi_id));
        int lo_page = -1, hi_page = -1;
        if (p.page_table && p.page_width > 0) {
            const int* pages = p.page_table + row.request * p.page_width;
            const auto lookup = [&](int id) {
                const uint32_t logical = static_cast<uint32_t>(id) / kBlocksPerPage;
                return logical < p.page_width ? pages[logical] : -1;
            };
            lo_page = lookup(lo_id);
            hi_page = lookup(hi_id);
        }
        const Block lo = resolve_block<true>(p, row, indices, lane, lo_id, lo_page);
        const Block hi = resolve_block<true>(p, row, indices, lane + kWave, hi_id, hi_page);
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
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)) | 0x80000000u;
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

template<bool Compact, int HeadGroups>
__device__ __forceinline__ void load_query(
    const uint64_t* q, Panel* tile, int wave, int lane, Query<HeadGroups>& query) {
    // Each BM128 wave borrows only its own K slots for Q.
    // In the compact layout the two Q groups reuse the same slots in turn.
    constexpr int parallel = Compact ? 1 : HeadGroups;
    const int first_block = Compact ? wave : 2 * wave;
    #pragma unroll
    for (int base = 0; base < HeadGroups; base += parallel) {
        #pragma unroll
        for (int i = 0; i < parallel; ++i) {
            const int head = (wave * HeadGroups + base + i) * kMmacM;
            // Share the N16 descriptor across both halves.
            load_block(q + head * (kQkDim / kPack), kMmacM, tile, first_block + i, lane);
        }
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int i = 0; i < parallel; ++i) {
            Words data[kPanels];
            read_full_k(tile + block_slot(first_block + i), data);
            wait_k<0>(data);
            #pragma unroll
            for (int d = 0; d < kPanels; ++d) {
                query[base + i][2 * d] = fragment<0>(data[d]);
                query[base + i][2 * d + 1] = fragment<1>(data[d]);
            }
        }
    }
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
// scheduling barriers and let AICC track the individual LDS dependencies.
template<auto Plan, int I, int Count, int HeadGroups>
__device__ __forceinline__ void qk_step(
    const Panel* tile, const Query<HeadGroups>& query, Scores<HeadGroups>& scores, Words (&regs)[2][Count]) {
    if constexpr (I + 1 < Plan.size) {
        read_k_group<Plan.spans[I + 1]>(tile, regs[(I + 1) % 2]);
        __builtin_amdgcn_sched_barrier(0);
    }
    accumulate_qk(query, scores, regs[I % 2], Plan.spans[I]);
    if constexpr (I + 1 < Plan.size) {
        __builtin_amdgcn_sched_barrier(0);
        qk_step<Plan, I + 1>(tile, query, scores, regs);
    }
}

template<int Count, auto Plan, int HeadGroups>
__device__ __forceinline__ void qk_prefill(
    const Panel* tile, const Query<HeadGroups>& query, Scores<HeadGroups>& scores) {
    Words regs[2][Count];
    read_k_group<Plan.spans[0]>(tile, regs[0]);
    qk_step<Plan, 0>(tile, query, scores, regs);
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

template<int HeadGroups>
__device__ __forceinline__ void mask_scores(
    const BlockMap& blocks, int first, int octet, Scores<HeadGroups>& scores) {
    #pragma unroll
    for (int n = 0; n < kBlocksPerTile; ++n) {
        const int count = blocks.get(first + n).count;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (octet * 4 + j >= count) {
                #pragma unroll
                for (int m = 0; m < HeadGroups; ++m) scores[m][n][j] = -INFINITY;
            }
        }
    }
}

__device__ __forceinline__ float score_max(const Accum (&scores)[kBlocksPerTile]) {
    float tile_max = -INFINITY;
    #pragma unroll
    for (int n = 0; n < kBlocksPerTile; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) tile_max = fmaxf(tile_max, scores[n][j]);
    }
    return wave_head_max(tile_max);
}

// The four heads in a transposed PV accumulator have different softmax scales.
__device__ __forceinline__ Accum head_scales(float scale, int first) {
    Accum factors;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        factors[j] = __uint_as_float(__builtin_amdgcn_ds_bpermute((first + j) * 4, __float_as_uint(scale)));
    return factors;
}

template<bool Split>
__device__ __forceinline__ void softmax(
    float tile_max, float alpha, float p_scale,
    Accum (&scores)[kBlocksPerTile], Accum (&numerator)[kVFragments],
    float& maximum, float& denominator, Fragment (&prob)[kGroups]) {
    const float next_max = fmaxf(maximum, tile_max);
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
    denominator = denominator * rescale + wave_head_sum(local_sum);
    maximum = next_max;
    if constexpr (Split) {
        // V^T * P^T produces four heads per lane, one per FP32 accumulator.
        const int head = (threadIdx.x % kWave) / kMmacM * 4;
        const Accum factors = head_scales(rescale, head);
        #pragma unroll
        for (int panel = 0; panel < kVFragments; ++panel) numerator[panel] *= factors;
    } else {
        #pragma unroll
        for (int panel = 0; panel < kVFragments; ++panel) numerator[panel] *= rescale;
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

template<bool Compact, int Group>
__device__ __forceinline__ void read_v_group(const Panel* tile, Words (&v)[kValuePairs]) {
    // The first pair of compact N0..63 was saved before the phase 2 MLS.
    // Tie the outputs together so AICC can issue several reads before
    // waiting on the group. The empty asm emits no ISA instructions.
    constexpr bool saved = Compact && Group < 2;
    VPair a;
    if constexpr (!saved) a = read_v_panel<Compact, Group, 0>(tile);
    auto b = read_v_panel<Compact, Group, 1>(tile);
    auto c = read_v_panel<Compact, Group, 2>(tile);
    if constexpr (saved) {
        asm volatile("" : "+v"(b), "+v"(c));
    } else {
        asm volatile("" : "+v"(a), "+v"(b), "+v"(c));
        v[0] = a.lo;
        v[1] = a.hi;
    }
    v[2] = b.lo;
    v[3] = b.hi;
    v[4] = c.lo;
    v[5] = c.hi;
}

template<int HeadGroups>
struct PVGroup {
    Words v[kValuePairs];
    Fragment p[HeadGroups];
};

template<bool Split, bool Reverse = false, bool HighFirst = false, int HeadGroups>
__device__ __forceinline__ void accumulate_pv(
    const PVGroup<HeadGroups>& group, Accum (&numerator)[HeadGroups][kVFragments]) {
    #pragma unroll
    for (int i = 0; i < kValuePairs; ++i) {
        // Consume pending D64 panels in reverse order. For compact early V,
        // use the upper D32 first so the saved ALT4 operands stay in place.
        // Both changes only reorder independent columns, never the K reduction.
        const int panel = Reverse ? kValuePanels - 1 - i / 2 : i / 2;
        const int d = panel * 2 + ((i & 1) ^ static_cast<int>(HighFirst));
        #pragma unroll
        for (int m = 0; m < HeadGroups; ++m) {
            auto& even = numerator[m][2 * d];
            auto& odd = numerator[m][2 * d + 1];
            // Swapping MMAC operands computes (PV)^T for FP32 partials.
            // K and V always use the original MLS layout.
            const Fragment p = group.p[m];
            const auto v0 = fragment<0>(group.v[d]);
            const auto v1 = fragment<1>(group.v[d]);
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

template<bool Split, bool Compact, int HeadGroups = 2>
__global__ __launch_bounds__(256, 1) void attention_kernel(AttentionParams p) {
#if defined(__gfx938__)
    static_assert(HeadGroups == 1 || HeadGroups == 2);
    static_assert(!Compact || (!Split && HeadGroups == 2));
    constexpr bool half_heads = HeadGroups == 1;
    // BM128 single-split rows resolve both halves of the ID table together.
    constexpr bool paired = !half_heads && !Split;
    // Visit the longer causal rows first when a prefill spans many CTAs.
    const int row = Split ? blockIdx.y : p.rows - 1 - blockIdx.x;
    const int split = Split ? blockIdx.x / (half_heads ? 2 : 1) : 0;
    const int lane = threadIdx.x % kWave;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
    const int octet = lane / kMmacM;
    const int first_head = half_heads ? (Split ? blockIdx.x % 2 : blockIdx.z) * (kHeads / 2) : 0;
    const int head_base = first_head + wave * HeadGroups * kMmacM + lane % kMmacM;
    __shared__ Panel tile[Compact ? 20 : kBlocksPerTile * kPanels];

    const int* ids = p.indices + static_cast<int64_t>(row) * kTopK;
    // Overlap the common full-row ID fetch with Q and the row metadata.
    // Inactive lanes wrap inside the 128-slot row and never contribute.
    const int shift = Split ? __builtin_ctz(p.splits) : 0;
    const int slot = ((kTopK * split) >> shift) + lane;
    const int forecast = Split ? ids[slot & (kTopK - 1)] : -1;
    Query<HeadGroups> query;
    const auto* q = p.q + (static_cast<int64_t>(row) * kHeads + first_head) * (kQkDim / kPack);
    if constexpr (half_heads) {
        // Each BM64 wave reads its 16 heads directly in MMAC fragment order.
        const int head = wave * kMmacM + lane % kMmacM;
        #pragma unroll
        for (int d = 0; d < kQFragments; ++d)
            query[0][d] = __builtin_bit_cast(Fragment, q[head * (kQkDim / kPack) + 4 * d + octet]);
    }
    const Row r = query_row(p, row);
    const int steps = (r.length + kBlocksPerTile - 1) / kBlocksPerTile;
    const int begin = Split ? (steps * split) >> shift : 0;
    const int end = Split ? (steps * (split + 1)) >> shift : steps;
    const bool tail_first = (r.length % kBlocksPerTile != 0) || (r.position % kBlockTokens != kBlockTokens - 1);
    const float scale = p.sm_scale * *p.q_scale * *p.k_scale;
    const float alpha = scale * kLog2E;
    const float p_scale = p.p_scale ? *p.p_scale : 1.0f;
    const float out_scale = p_scale == 0.0f ? 0.0f : *p.v_scale / p_scale;

    Accum numerator[HeadGroups][kVFragments]{};
    float maximum[HeadGroups];
    #pragma unroll
    for (int m = 0; m < HeadGroups; ++m) maximum[m] = -INFINITY;
    float denominator[HeadGroups]{};
    if (begin < end) {
        const BlockMap blocks = resolve_blocks<Split, paired>(
            p, r, ids, lane, begin, end, steps, tail_first, forecast);
        if constexpr (!half_heads) load_query<Compact>(q, tile, wave, lane, query);

        // Overlap the last N64 of PV with the next MLS.
        // Empty tiles leave the pending groups live until a load or drain.
        PVGroup<HeadGroups> pending[2];
        bool have_pending = false;
        for (int step = begin; step < end; ++step) {
            const int tile_id = Split ? step - begin : tile_index(step, steps, tail_first);
            const int first = tile_id * kBlocksPerTile;
            const bool full = blocks.full(first);
            if (!full && blocks.empty(first)) continue;

            const int a = Compact ? wave : 2 * wave;
            const int b = Compact ? wave + 4 : 2 * wave + 1;
            const Block lo_block = blocks.get(first, a, full);
            const Block hi_block = blocks.get(first, b, full);
            load_block(p.kv + lo_block.base, lo_block.count, tile, a, lane);
            if constexpr (Compact)
                load_panels<1>(p.kv + hi_block.base, hi_block.count, 0, tile + 16 + wave, lane);
            else
                load_block(p.kv + hi_block.base, hi_block.count, tile, b, lane);

            if (have_pending) {
                accumulate_pv<Split, paired>(pending[0], numerator);
                accumulate_pv<Split, paired>(pending[1], numerator);
            }
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            __syncthreads();

            Scores<HeadGroups> scores{};
            PVGroup<HeadGroups> early[2];
            if constexpr (Compact) {
                // Phase 1 holds N64 x D256 plus the next N64 x D64.
                // Consume the first 128 channels of the former and all 64
                // of the latter. Save D64..127 of the first N64 in VGPRs
                // for PV before overwriting those slots.
                constexpr KPlan<3> prefix{{{0, 0, 0, 2}, {8, 2, 0, 2}, {16, 4, 0, 1}}};
                qk_prefill<4, prefix>(tile, query, scores);
                const auto a0 = read_v_panel<true, 0, 0>(tile);
                const auto a1 = read_v_panel<true, 1, 0>(tile);
                early[0].v[0] = a0.lo;
                early[0].v[1] = a0.hi;
                early[1].v[0] = a1.lo;
                early[1].v[1] = a1.hi;
                __syncthreads();

                // Phase 2 overwrites exactly those 12 KiB. Overlap its MLS
                // with QK on the remaining 8 KiB of the first N64.
                const auto* src = p.kv + hi_block.base;
                load_pair<true>(src, hi_block.count, tile + 16 + wave, tile + block_slot(wave), lane);
                constexpr KPlan<4> left{{{4, 0, 2, 2}, {6, 1, 2, 2}, {12, 2, 2, 2}, {14, 3, 2, 2}}};
                qk_prefill<2, left>(tile, query, scores);
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
                __syncthreads();
                constexpr KPlan<6> right{{
                    {16, 4, 1, 1}, {18, 6, 1, 1}, {0, 4, 2, 2},
                    {2, 5, 2, 2}, {8, 6, 2, 2}, {10, 7, 2, 2},
                }};
                qk_prefill<2, right>(tile, query, scores);
            } else {
                constexpr KPlan<kBlocksPerTile> all{{
                    {0, 0, 0, 4}, {2, 1, 0, 4}, {8, 2, 0, 4}, {10, 3, 0, 4},
                    {16, 4, 0, 4}, {18, 5, 0, 4}, {24, 6, 0, 4}, {26, 7, 0, 4},
                }};
                if constexpr (paired || Split) qk_prefill<4, all>(tile, query, scores);
                else qk_full(tile, query, scores, all.spans);
            }
            if (!full) mask_scores(blocks, first, octet, scores);
            // Quantize P once per N128, including the tail.
            float maxima[HeadGroups];
            #pragma unroll
            for (int m = 0; m < HeadGroups; ++m) maxima[m] = score_max(scores[m]);
            Fragment prob[HeadGroups][kGroups];
            #pragma unroll
            for (int m = 0; m < HeadGroups; ++m)
                softmax<Split>(maxima[m], alpha, p_scale, scores[m], numerator[m],
                               maximum[m], denominator[m], prob[m]);

            #pragma unroll
            for (int m = 0; m < HeadGroups; ++m) {
                early[0].p[m] = prob[m][0];
                early[1].p[m] = prob[m][1];
                pending[0].p[m] = prob[m][2];
                pending[1].p[m] = prob[m][3];
            }
            read_v_group<Compact, 0>(tile, early[0].v);
            if constexpr (Split || Compact) read_v_group<Compact, 1>(tile, early[1].v);
            accumulate_pv<Split, false, Compact>(early[0], numerator);
            if constexpr (!Split && !Compact) read_v_group<false, 1>(tile, early[1].v);
            accumulate_pv<Split, false, Compact>(early[1], numerator);
            read_v_group<Compact, 2>(tile, pending[0].v);
            read_v_group<Compact, 3>(tile, pending[1].v);
            have_pending = true;
            __syncthreads();  // All waves have consumed the old LDS contents.
        }
        if (have_pending) {
            accumulate_pv<Split, paired>(pending[0], numerator);
            accumulate_pv<Split, paired>(pending[1], numerator);
        }
    }
    const int64_t output_row = Split ? static_cast<int64_t>(row) * p.splits + split : row;
    #pragma unroll
    for (int m = 0; m < HeadGroups; ++m) {
        const int64_t output_head = output_row * kHeads + head_base + m * kMmacM;
        store_output<Split>(p, output_head, octet, scale, out_scale,
                            numerator[m], maximum[m], denominator[m]);
    }
#endif
}

}  // namespace

void launch_attention(const AttentionParams& params, int compute_units, hipStream_t stream) {
    // Give small grids two CTAs per row/split. Single-split CTAs process
    // the entire KV selection, so retain BM128 once BM64 would need a
    // second CTA per CU. Shorter splits benefit from both resident CTAs.
    const int half_head_limit = compute_units / (params.splits == 1 ? 2 : params.splits);
    const bool half_heads = params.rows <= half_head_limit;
    const dim3 grid = params.splits > 1 ?
        dim3(params.splits * (half_heads ? 2 : 1), params.rows) : dim3(params.rows, 1, half_heads ? 2 : 1);
    if (params.splits > 1) {
        if (half_heads)
            attention_kernel<true, false, 1><<<grid, 256, 0, stream>>>(params);
        else
            attention_kernel<true, false><<<grid, 256, 0, stream>>>(params);
    } else if (half_heads) {
        attention_kernel<false, false, 1><<<grid, 256, 0, stream>>>(params);
    } else if (params.rows > 2 * compute_units) {
        // Long prefill benefits from three resident CTAs per CU.
        attention_kernel<false, true><<<grid, 256, 0, stream>>>(params);
    } else {
        attention_kernel<false, false><<<grid, 256, 0, stream>>>(params);
    }
}

}  // namespace msa2_stage3
