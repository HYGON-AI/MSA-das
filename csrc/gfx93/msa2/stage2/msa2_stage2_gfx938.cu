#include <cstdint>
#include <cstring>
#include <limits>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include "msa2_stage2.h"

namespace {

constexpr int kTopK = 128;
constexpr int kMaxBlocks = 65536;
constexpr int kBlockTokens = 16;
constexpr int kPageTokens = 128;
constexpr int kBlocksPerPage = kPageTokens / kBlockTokens;
constexpr int kWaveSize = 64;
constexpr int kPasses = 4;
constexpr int kHistogramSize = kPasses * 256;
constexpr int kRankBits = 8;  // A partial rank or the sentinel 128, independent of the radix.
constexpr int kWholeBin = kTopK;  // The ordinary rank is at most 127 since local >= 1.
constexpr unsigned kInvalidKey = ~0u;

enum class TopkMode { Direct, Segment, Merge };

struct alignas(8) Candidate {
    unsigned key;
    int id;
};

struct TopkParams {
    const float* score;
    const int* visible_blocks;
    int64_t stride;
    int init;
    int local;
    int* indices;
    int* lengths;
    Candidate* parts = nullptr;
    int segments = 0;
};

template <int Waves>
struct SelectionStorage {
    unsigned histogram[kHistogramSize];
    unsigned lower[Waves];
    unsigned upper[Waves];
    unsigned counts[Waves];
};

__device__ __forceinline__ unsigned score_key(unsigned bits) {
    // Order the original FP32 bits, including subnormals. Reserve 0 for absent
    // entries and the largest key for NaNs in the ranked range.
    const unsigned magnitude = bits & 0x7fffffffu;
    // Unsigned negation reverses negative values and maps -0 to the same key as +0.
    const unsigned key = (bits & 0x80000000u) ? 0u - bits : bits ^ 0x80000000u;
    return magnitude > 0x7f800000u ? kInvalidKey : key;
}

template <int Items>
__device__ __forceinline__ void load_keys(
    unsigned (&keys)[Items], const float* score, int start, int init, int end, int64_t stride) {
    // Consecutive IDs per thread make the final prefix scan stable. memcpy
    // allows vector loads even for rows with an odd stride or storage offset.
    static_assert(Items % 2 == 0);
    if (start + Items <= stride) {
        __builtin_memcpy(keys, score + start, sizeof(keys));
    } else if (start < end) {
        #pragma unroll
        for (int i = 0; i < Items; ++i)
            keys[i] = start + i < end ? __float_as_uint(score[start + i]) : 0;
    } else {
        #pragma unroll
        for (int i = 0; i < Items; ++i) keys[i] = 0;
        return;
    }
    // Stage1 scores are usually nonnegative. In unsigned bit order, any
    // negative value or NaN exceeds +inf. Exclude masked entries from the
    // check and arrange for the sign-bit flip to turn them into zero keys.
    const auto is_live = [&](int i) {
        return static_cast<unsigned>(start + i - init) < static_cast<unsigned>(end - init);
    };
    unsigned maximum = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const bool live = is_live(i);
        const unsigned raw = keys[i];
        maximum = max(maximum, live ? raw : 0u);
        keys[i] = live ? raw : 0x80000000u;
    }
    if (maximum <= 0x7f800000u) {
        #pragma unroll
        for (int i = 0; i < Items; ++i) keys[i] ^= 0x80000000u;
    } else {
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            keys[i] = is_live(i) ? score_key(keys[i]) : 0;
        }
    }
}

template <int Control>
__device__ __forceinline__ void reduce_pair(unsigned& lo, unsigned& hi) {
    // The last lane receives a full-wave result after the two row broadcasts.
    lo = min(lo, static_cast<unsigned>(__builtin_amdgcn_mov_dpp(lo, Control, 0xf, 0xf, true)));
    hi = max(hi, static_cast<unsigned>(__builtin_amdgcn_mov_dpp(hi, Control, 0xf, 0xf, true)));
}

template <bool Probe, int Waves, int Items>
__device__ __forceinline__ void reduce_bounds(
    SelectionStorage<Waves>& storage, const unsigned (&keys)[Items],
    int lane, int wave, bool probe_active, unsigned& lo, unsigned& hi) {
    lo = ~0u;
    hi = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        // Zero wraps to UINT_MAX, leaving lo = minimum live key minus one.
        lo = min(lo, keys[i] - 1u);
        hi = max(hi, keys[i]);
    }
    if constexpr (Probe) {
        // The minimum of the nonempty pair maxima is a lower bound for
        // the Nth winner if there are at least N such pairs. As for lo,
        // zero from an empty pair wraps to UINT_MAX and cannot lower it.
        const unsigned other = __builtin_amdgcn_mov_dpp(hi, 0xb1, 0xf, 0xf, true);
        if (probe_active) lo = max(hi, other) - 1u;
    }
    // XOR 1/2, row rotations 4/8, then row_bcast 15/31 to lane 63.
    reduce_pair<0xb1>(lo, hi);
    reduce_pair<0x4e>(lo, hi);
    reduce_pair<0x124>(lo, hi);
    reduce_pair<0x128>(lo, hi);
    reduce_pair<0x142>(lo, hi);
    reduce_pair<0x143>(lo, hi);
    if (lane == kWaveSize - 1) {
        storage.lower[wave] = lo;
        storage.upper[wave] = hi;
    }
    __syncthreads();
    // Large prefill tiles favor the unrolled reduction below.
    if constexpr (Waves >= 8 && Items <= 16) {
        // Each 16-lane DPP row reduces a copy of the wave bounds. Duplicate
        // wave zero for unused lanes, which leaves both extrema unchanged.
        static_assert(Waves <= 16);
        const int column = lane & 15;
        const int w = column < Waves ? column : 0;
        lo = storage.lower[w];
        hi = storage.upper[w];
        reduce_pair<0xb1>(lo, hi);
        reduce_pair<0x4e>(lo, hi);
        reduce_pair<0x124>(lo, hi);
        reduce_pair<0x128>(lo, hi);
        // Every DPP row now has the same bounds. Broadcast from lane 0
        // to keep the key width and radix shifts in scalar registers.
        lo = __builtin_amdgcn_readfirstlane(lo);
        hi = __builtin_amdgcn_readfirstlane(hi);
        return;
    }
    lo = ~0u;
    hi = 0;
    #pragma unroll
    for (int w = 0; w < Waves; ++w) {
        lo = min(lo, storage.lower[w]);
        hi = max(hi, storage.upper[w]);
    }
}

__device__ __forceinline__ unsigned row_prefix(unsigned x) {
    // Inclusive scan within each DPP row of 16.
    x += __builtin_amdgcn_mov_dpp(x, 0x111, 0xf, 0xf, true);
    x += __builtin_amdgcn_mov_dpp(x, 0x112, 0xf, 0xf, true);
    x += __builtin_amdgcn_mov_dpp(x, 0x114, 0xf, 0xf, true);
    x += __builtin_amdgcn_mov_dpp(x, 0x118, 0xf, 0xf, true);
    return x;
}

__device__ __forceinline__ unsigned wave_prefix(unsigned x) {
    x = row_prefix(x);
    // row_bcast:15 to odd rows, then row_bcast:31 to the upper half-wave.
    x += __builtin_amdgcn_update_dpp(0, x, 0x142, 0xa, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x143, 0xc, 0xf, true);
    return x;
}

template <int Bits>
__device__ __forceinline__ unsigned find_digit(const unsigned* histogram, int lane, int& rank) {
    // Seven-bit passes scan two bins per lane, eight-bit passes scan four.
    static_assert(Bits == 7 || Bits == 8);
    constexpr int kBins = 1 << Bits;
    constexpr int kPerLane = kBins / kWaveSize;
    const int top = kBins - 1 - lane * kPerLane;
    unsigned bins[kPerLane];
    unsigned sum = 0;
    #pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        bins[i] = histogram[top - i];
        sum += bins[i];
    }
    // Read the local result of the first lane whose inclusive count covers rank.
    const unsigned scan = wave_prefix(sum);
    const int winner = __builtin_ctzll(__ballot(scan >= rank));
    const unsigned delta = rank - (scan - sum);
    const unsigned a = bins[0];
    unsigned index, excluded;
    bool full;
    if constexpr (kPerLane == 2) {
        index = delta > a;
        excluded = index ? a : 0u;
        full = delta == a || delta == sum;
    } else {
        const unsigned b = a + bins[1], c = b + bins[2];
        index = (delta > a) + (delta > b) + (delta > c);
        excluded = delta > b ? (delta > c ? c : b) : (delta > a ? a : 0u);
        full = delta == a || delta == b || delta == c || delta == sum;
    }
    const unsigned found = ((top - index) << kRankBits) | (full ? kWholeBin : delta - excluded);
    const unsigned selected = __builtin_amdgcn_readlane(found, winner);
    rank = selected & ((1 << kRankBits) - 1);
    return selected >> kRankBits;
}

template <int Bits, int Items>
__device__ __forceinline__ unsigned radix_cut(
    unsigned* histogram, const unsigned (&keys)[Items], int width, int lane, int& rank) {
    constexpr int kBins = 1 << Bits;
    if (width == 1) return 1;  // All surviving scores tie.
    unsigned prefix = 0;
    unsigned mask = 0;
    // The first digit needs only a padding check. Later passes restrict
    // updates to the selected prefix and must continue to exclude key zero.
    if constexpr (Bits == 7) {
        const int shift = max(0, width - Bits);
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const unsigned key = keys[i];
            if (key) atomicAdd(&histogram[key >> shift], 1u);
        }
        __syncthreads();
        prefix = find_digit<Bits>(histogram, lane, rank) << shift;
        if (rank == kWholeBin || shift == 0) return max(1u, prefix);
        mask = ~0u << shift;
    }
    #pragma unroll 1
    for (int pass = Bits == 7 ? 1 : 0; pass < kPasses; ++pass) {
        const int shift = max(0, width - Bits * (pass + 1));
        unsigned* bins = histogram + pass * kBins;
        const unsigned lower = max(prefix, 1u);
        const unsigned upper = prefix | ~mask;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const unsigned key = keys[i];
            if (key - lower <= upper - lower)
                atomicAdd(&bins[(key >> shift) & (kBins - 1)], 1u);
        }
        __syncthreads();
        prefix |= find_digit<Bits>(bins, lane, rank) << shift;
        mask = ~0u << shift;
        if (rank == kWholeBin || shift == 0) break;
    }
    // A complete lowest bin may start at zero. Never include empty merge slots.
    return max(1u, prefix);
}

template <int Waves, int Items>
__device__ __forceinline__ unsigned select_mask(
    SelectionStorage<Waves>& storage, const unsigned (&keys)[Items], unsigned cut,
    int rank, int lane, int wave, int& offset) {
    static_assert(Items <= 32);
    unsigned selected = 0, equal = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) selected |= keys[i] >= cut ? 1u << i : 0;
    if (rank != kWholeBin) {
        #pragma unroll
        for (int i = 0; i < Items; ++i) equal |= keys[i] == cut ? 1u << i : 0;
        selected ^= equal;
    }
    // The two counts fit in 16 bits apiece. Break ties by increasing ID
    // and compact both sets together, so the output is already ID-sorted.
    const unsigned tally = __popc(selected) + (__popc(equal) << 16);
    const unsigned inclusive = wave_prefix(tally);
    if (lane == kWaveSize - 1) storage.counts[wave] = inclusive;
    __syncthreads();
    unsigned prior = inclusive - tally;
    if constexpr (Waves >= 8 && Items <= 16) {
        // The first DPP row covers all waves. Sum only preceding wave totals.
        static_assert(Waves <= 16);
        const unsigned count = lane < wave ? storage.counts[lane] : 0u;
        prior += __builtin_amdgcn_readlane(row_prefix(count), 15);
    } else {
        #pragma unroll
        for (int w = 0; w < Waves - 1; ++w)
            if (w < wave) prior += storage.counts[w];
    }
    if (rank == kWholeBin) {
        offset = prior;
        return selected;
    }
    const int equal_before = prior >> 16;
    offset = (prior & 0xffffu) + min(rank, equal_before);
    const int keep = rank - equal_before;
    if (keep <= 0) {
        equal = 0;
    } else if (__popc(equal) > keep) {
        unsigned excess = equal;
        for (int i = 0; i < keep; ++i) excess &= excess - 1;
        equal ^= excess;
    }
    return selected | equal;
}

// No score reads are needed when every visible block fits, or all
// slots are forced. Use the same rule for the fast and general paths.
__device__ __forceinline__ int fixed_id(int id, int visible, int init, bool invalid) {
    if (invalid || id >= visible) return -1;
    if (visible <= kTopK || id < init) return id;
    return visible - kTopK + id;
}

constexpr int kFillRows = 4;
constexpr int kFillPack = 4;
constexpr int kFillLanes = kTopK / kFillPack;
static_assert(kTopK % kFillPack == 0);

__global__ void fill_topk_kernel(TopkParams p, int rows) {
    const int row = blockIdx.x * kFillRows + threadIdx.x / kFillLanes;
    if (row >= rows) return;
    const int visible = p.visible_blocks[row];
    const bool invalid = visible < 0 || visible > p.stride || visible > kMaxBlocks;
    const int begin = threadIdx.x % kFillLanes * kFillPack;
    if (begin == 0) p.lengths[row] = invalid ? -1 : min(visible, kTopK);
    int ids[kFillPack];
    #pragma unroll
    for (int i = 0; i < kFillPack; ++i) {
        ids[i] = fixed_id(begin + i, visible, p.init, invalid);
    }
    // Caller-provided contiguous outputs need only be aligned to int.
    __builtin_memcpy(p.indices + int64_t(row) * kTopK + begin, ids, sizeof(ids));
}

template <int Threads, int Items, TopkMode Mode = TopkMode::Direct>
__global__ __launch_bounds__(Threads) void topk_kernel(TopkParams p) {
    constexpr int kWaves = Threads / kWaveSize;
    static_assert(Threads >= kTopK && Threads % kWaveSize == 0);
    constexpr int kTileSize = Threads * Items;

    const int tid = threadIdx.x;
    const int lane = tid % kWaveSize;
    const int wave = __builtin_amdgcn_readfirstlane(tid / kWaveSize);
    const int64_t row = blockIdx.x;
    const int visible = p.visible_blocks[row];
    const int need = kTopK - p.init - p.local;
    int* out = p.indices + row * kTopK;
    const bool invalid = visible < 0 || visible > p.stride || visible > kMaxBlocks;
    if (invalid || visible <= kTopK || need == 0) {
        if constexpr (Mode == TopkMode::Segment) return;
        if (tid == 0) p.lengths[row] = invalid ? -1 : min(visible, kTopK);
        if (tid < kTopK) out[tid] = fixed_id(tid, visible, p.init, invalid);
        return;
    }

    const int end = visible - p.local;
    const int segment = Mode == TopkMode::Segment ? blockIdx.y : 0;
    const int base = segment * kTileSize;
    const int start = base + tid * Items;
    Candidate* parts = nullptr;
    if constexpr (Mode != TopkMode::Direct)
        parts = p.parts + (row * p.segments + segment) * kTopK;
    unsigned keys[Items];
    int ids[Items];
    if constexpr (Mode == TopkMode::Merge) {
        // Each segment has 128 slots in ID order. A thread's consecutive
        // entries are either all in range or all padding, even on a short row.
        static_assert(kTopK % Items == 0);
        Candidate entries[Items] = {};
        if (start < p.segments * kTopK)
            __builtin_memcpy(entries, parts + start, sizeof(entries));
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            keys[i] = entries[i].key;
            ids[i] = entries[i].id;
        }
    } else {
        const float* score = p.score + row * p.stride;
        if constexpr (Mode == TopkMode::Segment) {
            const int first = max(p.init, base);
            const int size = max(0, min(end, base + kTileSize) - first);
            if (size <= need) {
                if (tid < kTopK) {
                    const int id = first + tid;
                    parts[tid] = tid < size ? Candidate{score_key(__float_as_uint(score[id])), id}
                                            : Candidate{};
                }
                return;
            }
        }
        load_keys(keys, score, start, p.init, end, p.stride);
    }

    __shared__ SelectionStorage<kWaves> storage;
    // Each digit owns its own bins. The bounds barrier also covers clearing.
    #pragma unroll
    for (int i = tid; i < kHistogramSize; i += Threads) storage.histogram[i] = 0;
    unsigned lo, hi;
    // Merge may contain holes between segments. Probe only contiguous
    // direct/segment input and fall back to exact min on a short live tail.
    constexpr bool kProbe = Mode != TopkMode::Merge && kTileSize >= 2048;
    bool probe_active = false;
    if constexpr (kProbe) {
        constexpr int span = 2 * Items;
        const int first = max(p.init, base) - base;
        const int last = min(end - base, kTileSize) - 1;
        probe_active = last / span - first / span + 1 >= need;
    }
    reduce_bounds<kProbe>(storage, keys, lane, wave, probe_active, lo, hi);
    if (hi == kInvalidKey) {
        if constexpr (Mode == TopkMode::Segment) {
            if (tid < kTopK) parts[tid] = {kInvalidKey, 0};
        } else {
            if (tid == 0) p.lengths[row] = -1;
            if (tid < kTopK) out[tid] = -1;
        }
        return;
    }
    if constexpr (Mode == TopkMode::Direct) {
        // With filtering, hi == lo+1 means that all *survivors* tie. Verify
        // uniformity before returning the first IDs without a selection scan.
        bool all_equal = hi == lo + 1;
        if (probe_active && all_equal) {
            bool other = false;
            #pragma unroll
            for (int i = 0; i < Items; ++i) other |= keys[i] != 0 && keys[i] != hi;
            all_equal = !__syncthreads_or(other);
        }
        if (all_equal) {
            if (tid == 0) p.lengths[row] = kTopK;
            if (tid < kTopK) out[tid] = tid < kTopK - p.local ? tid : visible - kTopK + tid;
            return;
        }
    }

    // Map survivors to [1, hi - lo]. Below-bound keys become padding.
    const int width = 32 - __clz(hi - lo);
    #pragma unroll
    for (int i = 0; i < Items; ++i) keys[i] = max(keys[i], lo) - lo;
    int rank = need;
    // The 128-bin scan is cheaper for compact score ranges on wide CTAs.
    // Keep 256 bins for wide ranges to reduce collisions and cover all 32 bits.
    // On larger direct grids, an extra pass in just one row can dominate
    // the launch. Merges have at most 2048 candidates regardless of stride.
    constexpr bool kNarrow = Threads >= 512 && (Mode == TopkMode::Merge || Items == 12);
    constexpr int kNarrowWidth = 25;
    static_assert(kNarrowWidth <= 7 * kPasses);
    const bool small_grid = Mode == TopkMode::Merge || gridDim.x <= 8;
    const unsigned cut = kNarrow && small_grid && width <= kNarrowWidth
        ? radix_cut<7>(storage.histogram, keys, width, lane, rank)
        : radix_cut<8>(storage.histogram, keys, width, lane, rank);
    int offset;
    unsigned hits = select_mask(storage, keys, cut, rank, lane, wave, offset);
    if constexpr (Mode == TopkMode::Segment) {
        // A candidate discarded here already has "need" better IDs in its own
        // segment. Restore the original keys for comparison across segments.
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            if (hits & (1u << i)) parts[offset++] = {keys[i] + lo, start + i};
        }
        if (tid >= need && tid < kTopK) parts[tid] = {};
        return;
    }

    offset += p.init;
    if constexpr (Mode == TopkMode::Merge) {
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            if (hits & (1u << i)) out[offset++] = ids[i];
        }
    } else {
        while (hits) {
            out[offset++] = start + __builtin_ctz(hits);
            hits &= hits - 1;
        }
    }
    if (tid == 0) p.lengths[row] = kTopK;
    if (tid < p.init) out[tid] = tid;
    if (tid >= kTopK - p.local && tid < kTopK) out[tid] = visible - kTopK + tid;
}

__global__ __launch_bounds__(kTopK) void expand_kernel(
    const int* indices, const int* lengths, const int* offsets, const int* seq_lens,
    const int* pages, int64_t rows, int64_t batch, int64_t width, int* tokens) {
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    const int length = lengths[row];
    __shared__ int64_t request;
    __shared__ int query_pos;
    __shared__ int bases[kTopK];
    __shared__ int counts[kTopK];
    if (tid == 0) {
        query_pos = -1;
        if (length > 0 && length <= kTopK) {
            // Find the last request start <= row, skipping empty query segments.
            int64_t lo = 0;
            int64_t hi = batch;
            while (lo + 1 < hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (offsets[mid] <= row) lo = mid;
                else hi = mid;
            }
            request = lo;
            const int start = offsets[lo];
            const int stop = offsets[lo + 1];
            const int seq_len = seq_lens[lo];
            if (start >= 0 && start <= row && row < stop && stop <= rows && seq_len >= stop - start)
                query_pos = seq_len - static_cast<int>(stop - row);
        }
    }
    __syncthreads();

    int base = -1;
    int count = 0;
    if (query_pos >= 0 && tid < length) {
        const int block = indices[row * kTopK + tid];
        if (block >= 0 && block <= query_pos / kBlockTokens && block / kBlocksPerPage < width) {
            const int physical = pages[request * width + block / kBlocksPerPage];
            if (physical >= 0 && physical <= INT32_MAX / kPageTokens) {
                base = physical * kPageTokens + (block % kBlocksPerPage) * kBlockTokens;
                count = min(kBlockTokens, query_pos - block * kBlockTokens + 1);
            }
        }
    }
    bases[tid] = base;
    counts[tid] = count;
    __syncthreads();

    constexpr int kTokenSlots = kTopK * kBlockTokens;
    int* out = tokens + row * kTokenSlots;
    for (int slot = tid; slot < kTokenSlots; slot += kTopK) {
        const int block_slot = slot / kBlockTokens;
        const int offset = slot % kBlockTokens;
        out[slot] = offset < counts[block_slot] ? bases[block_slot] + offset : -1;
    }
}

void check_device() {
    const char* arch = at::cuda::getCurrentDeviceProperties()->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx938", 6) == 0 && (arch[6] == ':' || arch[6] == '\0'),
                "MSA2 Stage2 / Expand requires gfx938, got ", arch);
}

void check_launch(const char* op) {
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, op, " launch failed: ", hipGetErrorString(error));
}

template <int SegmentSize, int Threads>
void launch_segmented(TopkParams p, int rows, const at::TensorOptions& options, hipStream_t stream) {
    static_assert(Threads == 256 || Threads == 512);
    static_assert(kMaxBlocks % SegmentSize == 0 && SegmentSize % Threads == 0);
    const int limit = p.stride < kMaxBlocks ? static_cast<int>(p.stride) : kMaxBlocks;
    p.segments = (limit + SegmentSize - 1) / SegmentSize;
    // Both kernels run on the allocating stream, including during graph capture.
    auto parts = at::empty({rows, p.segments, kTopK, static_cast<int64_t>(sizeof(Candidate))},
                           options.dtype(at::kByte));
    p.parts = reinterpret_cast<Candidate*>(parts.data_ptr<uint8_t>());
    topk_kernel<Threads, SegmentSize / Threads, TopkMode::Segment>
        <<<dim3(rows, p.segments), Threads, 0, stream>>>(p);
    check_launch("msa2_stage2_topk_select segments");
    // Host dispatch bounds all three segment sizes to at most 16 segments.
    // Each segment emits 128 slots. Size the merge by the actual grid.
    TORCH_INTERNAL_ASSERT(p.segments <= 16);
    if (p.segments > 8)
        topk_kernel<512, 4, TopkMode::Merge><<<rows, 512, 0, stream>>>(p);
    else
        topk_kernel<Threads, 8 * kTopK / Threads, TopkMode::Merge><<<rows, Threads, 0, stream>>>(p);
}

void check_int_tensor(
    const at::Tensor& tensor, const at::Device& device, at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == at::kInt &&
                    tensor.is_contiguous() && tensor.sizes() == shape,
                name, " must be contiguous int32 ", shape, " on ", device);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> msa2_stage2_topk_select(
    const at::Tensor& score, const at::Tensor& visible_blocks,
    int64_t init_blocks, int64_t local_blocks,
    const std::optional<at::Tensor>& out_indices, const std::optional<at::Tensor>& out_lengths) {
    TORCH_CHECK(score.is_cuda() && score.scalar_type() == at::kFloat &&
                    score.dim() == 2 && score.is_contiguous(),
                "score must be contiguous CUDA float32 [R, S]");
    TORCH_CHECK(init_blocks >= 0 && init_blocks < kTopK &&
                    local_blocks >= 1 && local_blocks <= kTopK - init_blocks,
                "forced blocks require init_blocks >= 0, local_blocks >= 1 and a sum <= 128");
    const auto device = score.device();
    c10::cuda::CUDAGuard guard{device};
    check_device();
    const int64_t rows = score.size(0);
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "row count exceeds the launch grid limit");
    check_int_tensor(visible_blocks, device, {rows}, "visible_blocks");

    const auto options = visible_blocks.options();
    auto indices = out_indices ? *out_indices : at::empty({rows, kTopK}, options);
    auto lengths = out_lengths ? *out_lengths : at::empty({rows}, options);
    check_int_tensor(indices, device, {rows, kTopK}, "out_indices");
    check_int_tensor(lengths, device, {rows}, "out_lengths");
    if (out_indices) {
        at::assert_no_overlap(indices, score);
        at::assert_no_overlap(indices, visible_blocks);
    }
    if (out_lengths) {
        at::assert_no_overlap(lengths, score);
        at::assert_no_overlap(lengths, visible_blocks);
    }
    if (out_indices && out_lengths) at::assert_no_overlap(indices, lengths);
    if (rows == 0) return {indices, lengths};

    const hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t stride = score.size(1);
    TopkParams params{score.data_ptr<float>(), visible_blocks.data_ptr<int>(), stride,
                      static_cast<int>(init_blocks), static_cast<int>(local_blocks),
                      indices.data_ptr<int>(), lengths.data_ptr<int>()};
    // Small row counts benefit from more waves in the same CTA before
    // paying for a second launch. More than one row per CU favors reuse.
    const int cu_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const bool many_rows = rows > cu_count;
    if (rows >= 256 && (stride <= kTopK || init_blocks + local_blocks == kTopK)) {
        const int blocks = (rows + kFillRows - 1) / kFillRows;
        fill_topk_kernel<<<blocks, kFillRows * kFillLanes, 0, stream>>>(params, static_cast<int>(rows));
    } else if (stride <= 256) {
        topk_kernel<128, 2><<<rows, 128, 0, stream>>>(params);
    } else if (stride <= 512 || init_blocks + local_blocks == kTopK) {
        topk_kernel<128, 4><<<rows, 128, 0, stream>>>(params);
    } else if (many_rows && stride <= 768) {
        topk_kernel<192, 4><<<rows, 192, 0, stream>>>(params);
    } else if (stride <= 1024) {
        if (many_rows)
            topk_kernel<128, 8><<<rows, 128, 0, stream>>>(params);
        else
            topk_kernel<256, 4><<<rows, 256, 0, stream>>>(params);
    } else if (many_rows && stride <= 1536) {
        topk_kernel<192, 8><<<rows, 192, 0, stream>>>(params);
    } else if (!many_rows && stride <= 1792) {
        // Seven waves cover 1792 keys without enabling the 2048-key probe.
        topk_kernel<448, 4><<<rows, 448, 0, stream>>>(params);
    } else if (stride <= 2048) {
        topk_kernel<256, 8><<<rows, 256, 0, stream>>>(params);
    } else if (!many_rows && stride <= 4096) {
        topk_kernel<512, 8><<<rows, 512, 0, stream>>>(params);
    } else if (!many_rows && stride <= 6144) {
        topk_kernel<768, 8><<<rows, 768, 0, stream>>>(params);
    } else if (!many_rows && stride <= 8448) {
        topk_kernel<704, 12><<<rows, 704, 0, stream>>>(params);
    } else if (!many_rows && stride <= 9216) {
        topk_kernel<768, 12><<<rows, 768, 0, stream>>>(params);
    } else if (!many_rows && stride <= 9984) {
        topk_kernel<832, 12><<<rows, 832, 0, stream>>>(params);
    } else if (!many_rows && stride <= 10752) {
        topk_kernel<896, 12><<<rows, 896, 0, stream>>>(params);
    } else if (!many_rows && stride <= 12288) {
        topk_kernel<1024, 12><<<rows, 1024, 0, stream>>>(params);
    } else if (!many_rows && stride <= 16384) {
        // Seven or eight segments per row. Use wider CTAs while the grid
        // underfills the device, then favor more concurrent CTAs per CU.
        if (rows * 8 < cu_count)
            launch_segmented<2048, 512>(params, rows, options, stream);
        else if (rows < (cu_count + 2) / 3)
            launch_segmented<2048, 256>(params, rows, options, stream);
        else
            topk_kernel<1024, 16><<<rows, 1024, 0, stream>>>(params);
    } else if (!many_rows) {
        launch_segmented<4096, 512>(params, rows, options, stream);
    } else if (stride <= 3072) {
        topk_kernel<256, 12><<<rows, 256, 0, stream>>>(params);
    } else if (stride <= 4096) {
        topk_kernel<256, 16><<<rows, 256, 0, stream>>>(params);
    } else if (stride <= 6144) {
        topk_kernel<256, 24><<<rows, 256, 0, stream>>>(params);
    } else if (stride <= 8192) {
        topk_kernel<256, 32><<<rows, 256, 0, stream>>>(params);
    } else if (stride <= 9216) {
        topk_kernel<384, 24><<<rows, 384, 0, stream>>>(params);
    } else if (stride <= 10240) {
        topk_kernel<512, 20><<<rows, 512, 0, stream>>>(params);
    } else if (stride <= 16384) {
        topk_kernel<512, 32><<<rows, 512, 0, stream>>>(params);
    } else {
        launch_segmented<8192, 256>(params, rows, options, stream);
    }
    check_launch("msa2_stage2_topk_select");
    return {indices, lengths};
}

at::Tensor msa2_expand_block_indexes(
    const at::Tensor& indices, const at::Tensor& lengths, const at::Tensor& cu_seqlens_q,
    const at::Tensor& seq_lens, const at::Tensor& main_page_table) {
    TORCH_CHECK(indices.is_cuda() && indices.dim() == 2, "indices must be CUDA [R, 128]");
    TORCH_CHECK(main_page_table.dim() == 2, "main_page_table must be [B, max_pages]");
    const auto device = indices.device();
    c10::cuda::CUDAGuard guard{device};
    check_device();
    const int64_t rows = indices.size(0);
    const int64_t batch = main_page_table.size(0);
    const int64_t width = main_page_table.size(1);
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "row count exceeds the launch grid limit");
    TORCH_CHECK(rows == 0 || batch > 0, "nonempty indices require at least one request");
    check_int_tensor(indices, device, {rows, kTopK}, "indices");
    check_int_tensor(lengths, device, {rows}, "lengths");
    check_int_tensor(cu_seqlens_q, device, {batch + 1}, "cu_seqlens_q");
    check_int_tensor(seq_lens, device, {batch}, "seq_lens");
    check_int_tensor(main_page_table, device, {batch, width}, "main_page_table");

    auto tokens = at::empty({rows, kTopK * kBlockTokens}, indices.options());
    if (rows == 0) return tokens;
    expand_kernel<<<rows, kTopK, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        indices.data_ptr<int>(), lengths.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),
        seq_lens.data_ptr<int>(), main_page_table.data_ptr<int>(), rows, batch, width,
        tokens.data_ptr<int>());
    check_launch("msa2_expand_block_indexes");
    return tokens;
}
