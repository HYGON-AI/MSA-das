#include <hip/hip_runtime.h>

#include "msa2_stage3_launch.h"

namespace msa2_stage3 {
namespace {

#if defined(__gfx938__)

constexpr int kThreads = 256;
constexpr int kWave = 64;
constexpr int kMmacM = 16;
constexpr int kMmacN = 16;
constexpr int kMmacK = 32;
constexpr int kPack = 8;
constexpr int kHeadsPerWave = kHeads / (kThreads / kWave);
constexpr int kHeadGroups = kHeadsPerWave / kMmacM;
constexpr int kBlocksPerTile = kTileTokens / kBlockTokens;
constexpr int kBlocksPerPage = kPageTokens / kBlockTokens;

using Fragment = int8_t __attribute__((ext_vector_type(kPack)));
using Accum = float __attribute__((ext_vector_type(4)));

struct Row {
    int request;
    int position;
    int length;
    int flat_start;
};

struct Tile {
    Row row;
    int64_t base[kBlocksPerTile];
    int count[kBlocksPerTile];
    uint64_t k[kTileTokens][kQkDim / kPack];
    uint64_t v[kVDim][kTileTokens / kPack];
};

__device__ __forceinline__ Row query_row(const AttentionParams& p, int row) {
    const int valid = p.lengths[row];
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

__device__ __forceinline__ void resolve_block(
    const AttentionParams& p, Tile& tile, const int* indices, int block_slot, int slot) {
    int count = 0;
    int64_t base = 0;
    if (slot < tile.row.length) {
        const int id = indices[slot];
        if (id >= 0 && id <= tile.row.position / kBlockTokens) {
            const int token = id * kBlockTokens;
            count = min(kBlockTokens, tile.row.position - token + 1);
            if (p.page_table) {
                const int logical_page = id / kBlocksPerPage;
                const int page = logical_page < p.page_width
                    ? p.page_table[tile.row.request * p.page_width + logical_page] : -1;
                if (page >= 0 && page < p.kv_size) {
                    base = page * p.page_stride / kPack +
                        (id % kBlocksPerPage) * kBlockTokens * (kQkDim / kPack);
                } else {
                    count = 0;
                }
            } else {
                base = (static_cast<int64_t>(tile.row.flat_start) + token) * (kQkDim / kPack);
            }
        }
    }
    tile.base[block_slot] = base;
    tile.count[block_slot] = count;
}

template<int Delta, uint64_t Mask>
__device__ __forceinline__ uint64_t transpose_step(uint64_t bytes, int lane) {
    // Exchange one bit of the token lane with the corresponding byte-position bit.
    const auto low = __shfl_xor(static_cast<uint32_t>(bytes), Delta, kWave);
    const auto high = __shfl_xor(static_cast<uint32_t>(bytes >> 32), Delta, kWave);
    const uint64_t other = (static_cast<uint64_t>(high) << 32) | low;
    if (lane & Delta) return (bytes & ~Mask) | ((other & ~Mask) >> (Delta * 8));
    return (bytes & Mask) | ((other & Mask) << (Delta * 8));
}

__device__ __forceinline__ void gather_kv(const AttentionParams& p, Tile& tile, int tid) {
    const int lane = tid % kWave;
    const int chunk = tid / kPack;
    const int token_in_group = tid % kPack;
    // Each lane loads eight consecutive channels of one token. Groups of eight
    // lanes also transpose the bytes into the PV view, using the same GMEM load.
    for (int group = 0; group < kTileTokens / kPack; ++group) {
        const int token = group * kPack + token_in_group;
        const int block = token / kBlockTokens;
        const int within = token % kBlockTokens;
        uint64_t bytes = 0;
        if (within < tile.count[block])
            bytes = p.kv[tile.base[block] + within * (kQkDim / kPack) + chunk];
        tile.k[token][chunk ^ (token & 15)] = bytes;
        if (chunk >= kVOffset / kPack) {
            bytes = transpose_step<1, 0x00ff00ff00ff00ffULL>(bytes, lane);
            bytes = transpose_step<2, 0x0000ffff0000ffffULL>(bytes, lane);
            bytes = transpose_step<4, 0x00000000ffffffffULL>(bytes, lane);
            const int dim = chunk * kPack + token_in_group - kVOffset;
            tile.v[dim][group ^ (dim & 15)] = bytes;
        }
    }
}

__device__ __forceinline__ float wave_head_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, kWave));
    return fmaxf(x, __shfl_xor(x, 32, kWave));
}

__device__ __forceinline__ float wave_head_sum(float x) {
    x += __shfl_xor(x, 16, kWave);
    return x + __shfl_xor(x, 32, kWave);
}

__device__ __forceinline__ int pack4(Accum values, float scale) {
    int word = __builtin_hcu_cvt_pk_fp8_f32(values[0] * scale, values[1] * scale, 0, false);
    return __builtin_hcu_cvt_pk_fp8_f32(values[2] * scale, values[3] * scale, word, true);
}

__device__ __forceinline__ Fragment probability_fragment(
    Accum lower, Accum upper, float scale, int lane_row, int octet) {
    // QK distributes each 16-token result across four octets of four values.
    // PV needs eight consecutive probabilities per octet over a 32-token tile.
    const int src = lane_row + (octet & 1) * 32;
    const int lo = pack4(lower, scale);
    const int hi = pack4(upper, scale);
    const uint32_t lo0 = __shfl(lo, src, kWave);
    const uint32_t lo1 = __shfl(lo, src + 16, kWave);
    const uint32_t hi0 = __shfl(hi, src, kWave);
    const uint32_t hi1 = __shfl(hi, src + 16, kWave);
    const uint64_t bytes = octet < 2 ? (static_cast<uint64_t>(lo1) << 32) | lo0
                                     : (static_cast<uint64_t>(hi1) << 32) | hi0;
    return __builtin_bit_cast(Fragment, bytes);
}

__device__ __forceinline__ void attention_step(
    const Tile& tile, const Fragment (&query)[kQkDim / kMmacK],
    Accum (&numerator)[kVDim / kMmacN], float& maximum, float& denominator,
    float alpha, float p_scale, int lane_row, int octet) {
    Accum scores[kTileTokens / kMmacN];
    float tile_max = -INFINITY;
#pragma unroll
    for (int n = 0; n < kTileTokens / kMmacN; ++n) {
        Accum score{};
        const int token = n * kMmacN + lane_row;
#pragma unroll
        for (int k = 0; k < kQkDim / kMmacK; ++k) {
            const int chunk = k * (kMmacK / kPack) + octet;
            const auto key = __builtin_bit_cast(Fragment, tile.k[token][chunk ^ (token & 15)]);
            score = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(query[k], key, score, true, false);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (octet * 4 + j >= tile.count[n]) score[j] = -INFINITY;
            tile_max = fmaxf(tile_max, score[j]);
        }
        scores[n] = score;
        // Bound the scheduler's LDS lookahead to one 16-token QK microtile.
        __builtin_amdgcn_sched_barrier(0);
    }
    tile_max = wave_head_max(tile_max);
    if (tile_max == -INFINITY) return;
    const float next_max = fmaxf(maximum, tile_max);
    const float rescale = exp2f((maximum - next_max) * alpha);
    float local_sum = 0.0f;
#pragma unroll
    for (int n = 0; n < kTileTokens / kMmacN; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float weight = exp2f((scores[n][j] - next_max) * alpha);
            local_sum += weight;
            scores[n][j] = weight;
        }
    }
    denominator = denominator * rescale + wave_head_sum(local_sum);
    maximum = next_max;
#pragma unroll
    for (int panel = 0; panel < kVDim / kMmacN; ++panel) numerator[panel] *= rescale;

#pragma unroll
    for (int k = 0; k < kTileTokens / kMmacK; ++k) {
        const auto prob = probability_fragment(scores[2 * k], scores[2 * k + 1], p_scale, lane_row, octet);
        const int chunk = k * (kMmacK / kPack) + octet;
#pragma unroll
        for (int panel = 0; panel < kVDim / kMmacN; ++panel) {
            const int dim = panel * kMmacN + lane_row;
            const auto value = __builtin_bit_cast(Fragment, tile.v[dim][chunk ^ (dim & 15)]);
            numerator[panel] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                prob, value, numerator[panel], true, false);
            if ((panel + 1) % 4 == 0) __builtin_amdgcn_sched_barrier(0);
        }
    }
}

#endif  // __gfx938__

template<bool Split>
__global__ __launch_bounds__(256, 1) void attention_kernel(AttentionParams p) {
#if defined(__gfx938__)
    const int row = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane_row = tid % kMmacM;
    const int octet = (tid % kWave) / kMmacM;
    const int head_base = (tid / kWave) * kHeadsPerWave + lane_row;
    __shared__ Tile tile;
    if (tid == 0) tile.row = query_row(p, row);
    __syncthreads();

    const int length = tile.row.length;
    const int steps = (length + kBlocksPerTile - 1) / kBlocksPerTile;
    const int begin = Split ? steps * split / p.splits : 0;
    const int end = Split ? steps * (split + 1) / p.splits : steps;
    const bool tail_first = (length % kBlocksPerTile != 0) || (tile.row.position % kBlockTokens != kBlockTokens - 1);
    const int* indices = p.indices + static_cast<int64_t>(row) * kTopK;
    const float scale = p.sm_scale * *p.q_scale * *p.k_scale;
    const float alpha = scale * kLog2E;
    const float p_scale = p.p_scale ? *p.p_scale : 1.0f;
    const float out_scale = p_scale == 0.0f ? 0.0f : *p.v_scale / p_scale;

    Fragment query[kHeadGroups][kQkDim / kMmacK];
    Accum numerator[kHeadGroups][kVDim / kMmacN]{};
    float maximum[kHeadGroups];
    float denominator[kHeadGroups]{};
#pragma unroll
    for (int m = 0; m < kHeadGroups; ++m) {
        maximum[m] = -INFINITY;
        if (begin < end) {
            const int head = head_base + m * kMmacM;
            const auto* q = p.q + (static_cast<int64_t>(row) * kHeads + head) * (kQkDim / kPack);
#pragma unroll
            for (int k = 0; k < kQkDim / kMmacK; ++k)
                query[m][k] = __builtin_bit_cast(Fragment, q[k * (kMmacK / kPack) + octet]);
        }
    }
    for (int step = begin; step < end; ++step) {
        const int tile_id = tail_first ? (step == 0 ? steps - 1 : step - 1) : step;
        if (tid < kBlocksPerTile)
            resolve_block(p, tile, indices, tid, tile_id * kBlocksPerTile + tid);
        __syncthreads();
        gather_kv(p, tile, tid);
        __syncthreads();
#pragma unroll
        for (int m = 0; m < kHeadGroups; ++m) {
            attention_step(tile, query[m], numerator[m], maximum[m], denominator[m], alpha, p_scale,
                           lane_row, octet);
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();  // Both QK and PV have finished reading the tile.
    }

    const int64_t output_row = Split ? static_cast<int64_t>(row) * p.splits + split : row;
#pragma unroll
    for (int m = 0; m < kHeadGroups; ++m) {
        const int head = head_base + m * kMmacM;
        const int64_t output_head = output_row * kHeads + head;
        const bool live = denominator[m] > 0.0f;
        const float inv = live ? out_scale / denominator[m] : 0.0f;
        auto* lse = Split ? p.partial_lse : p.lse;
        if (lse && octet == 0)
            lse[output_head] = live ? scale * maximum[m] + logf(denominator[m]) : -INFINITY;
#pragma unroll
        for (int panel = 0; panel < kVDim / kMmacN; ++panel) {
            const int64_t offset = output_head * kVDim + panel * kMmacN + octet * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float value = live ? numerator[m][panel][j] * inv : 0.0f;
                if constexpr (Split) p.partial_o[offset + j] = value;
                else p.out[offset + j] = c10::BFloat16(value);
            }
        }
    }
#endif
}

}  // namespace

void launch_attention(const AttentionParams& params, hipStream_t stream) {
    if (params.splits == 1)
        attention_kernel<false><<<params.rows, 256, 0, stream>>>(params);
    else
        attention_kernel<true><<<dim3(params.rows, params.splits), 256, 0, stream>>>(params);
}

}  // namespace msa2_stage3
