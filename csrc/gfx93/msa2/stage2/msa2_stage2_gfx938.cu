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
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / kWaveSize;
constexpr int kItemsPerThread = 4;
constexpr int kTileSize = kThreads * kItemsPerThread;
constexpr int kCompactSlack = 256;
constexpr int kPoolCapacity = kTopK + kCompactSlack + kTileSize;
constexpr int kRadix = 16;
constexpr uint32_t kIdMask = kMaxBlocks - 1;

using Key = uint64_t;

struct SelectionStorage {
    Key pool[kPoolCapacity];
    Key survivors[kTopK];
    Key prefix;
    int histogram[kWaves][kRadix];
    int wave_counts[kWaves];
    int survivor_count;
    int sorted_ids[kTopK];
};

__device__ __forceinline__ Key candidate_key(uint32_t bits, int id) {
    // Normalize signed zero and order by the FP32 bits, including subnormals.
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
    return (static_cast<Key>(ordered) << 16) | (kIdMask ^ static_cast<uint32_t>(id));
}

__device__ __forceinline__ void append_tile(
    SelectionStorage& storage, const Key (&keys)[kItemsPerThread], unsigned hits,
    int& size, int tid) {
    const int lane = tid % kWaveSize;
    const int wave = tid / kWaveSize;
    const int count = __popc(hits);
    int inclusive = count;
#pragma unroll
    for (int delta = 1; delta < kWaveSize; delta *= 2) {
        const int left = __shfl_up(inclusive, delta, kWaveSize);
        if (lane >= delta) inclusive += left;
    }
    if (lane == kWaveSize - 1) storage.wave_counts[wave] = inclusive;
    __syncthreads();
    int offset = size + inclusive - count;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        const int wave_count = storage.wave_counts[w];
        if (w < wave) offset += wave_count;
        size += wave_count;
    }
    while (hits) {
        storage.pool[offset++] = keys[__ffs(hits) - 1];
        hits &= hits - 1;
    }
    __syncthreads();
}

__device__ __forceinline__ Key compact_pool(SelectionStorage& storage, int size, int need, int tid) {
    // Select the need-th largest full key with 8 score and 4 ID radix digits.
    // Counts are private to a wave to reduce contention on tied scores.
    int rank = need;
    Key prefix = 0;
    if (tid == 0) storage.survivor_count = 0;
    for (int shift = 44; shift >= 0; shift -= 4) {
        if (tid < kWaves * kRadix) storage.histogram[tid / kRadix][tid % kRadix] = 0;
        __syncthreads();
        for (int i = tid; i < size; i += kThreads) {
            const Key key = storage.pool[i];
            if ((key >> (shift + 4)) == prefix) {
                atomicAdd(&storage.histogram[tid / kWaveSize][(key >> shift) & (kRadix - 1)], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            for (int digit = kRadix - 1; digit >= 0; --digit) {
                int count = 0;
#pragma unroll
                for (int w = 0; w < kWaves; ++w) count += storage.histogram[w][digit];
                if (rank <= count) {
                    storage.prefix = (prefix << 4) | digit;
                    break;
                }
                rank -= count;
            }
        }
        __syncthreads();
        prefix = storage.prefix;
    }

    // IDs are unique, so exactly need keys are at or above the cutoff.
    for (int i = tid; i < size; i += kThreads) {
        const Key key = storage.pool[i];
        if (key >= prefix) storage.survivors[atomicAdd(&storage.survivor_count, 1)] = key;
    }
    __syncthreads();
    if (tid < need) storage.pool[tid] = storage.survivors[tid];
    __syncthreads();
    return prefix;
}

__device__ __forceinline__ int bitonic_step(int id, int partner, int tid, int span, int delta) {
    const bool lower = ((tid & span) == 0) == ((tid & delta) == 0);
    return lower ? min(id, partner) : max(id, partner);
}

__device__ __forceinline__ void store_sorted_ids(SelectionStorage& storage, int id, int tid, int* out) {
    // Sort the first two waves in opposite directions, then merge through LDS.
    if (tid < kTopK) {
#pragma unroll
        for (int span = 2; span <= kWaveSize; span *= 2) {
#pragma unroll
            for (int delta = span / 2; delta > 0; delta /= 2) {
                id = bitonic_step(id, __shfl_xor(id, delta, kWaveSize), tid, span, delta);
            }
        }
        storage.sorted_ids[tid] = id;
    }
    __syncthreads();
    if (tid < kTopK) {
        id = bitonic_step(id, storage.sorted_ids[tid ^ kWaveSize], tid, kTopK, kWaveSize);
#pragma unroll
        for (int delta = kWaveSize / 2; delta > 0; delta /= 2) {
            id = bitonic_step(id, __shfl_xor(id, delta, kWaveSize), tid, kTopK, delta);
        }
        out[tid] = id;
    }
}

__global__ __launch_bounds__(kThreads) void topk_kernel(
    const float* score, const int* visible_blocks, int64_t stride, int init, int local,
    int* indices, int* lengths) {
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    const int visible = visible_blocks[row];
    int* out = indices + row * kTopK;
    const int need = kTopK - init - local;
    if (visible < 0 || visible > stride || visible > kMaxBlocks) {
        if (tid == 0) lengths[row] = -1;
        if (tid < kTopK) out[tid] = -1;
        return;
    }
    if (visible <= kTopK || need == 0) {
        if (tid == 0) lengths[row] = min(visible, kTopK);
        if (tid < kTopK) {
            out[tid] = visible <= kTopK ? (tid < visible ? tid : -1)
                                       : (tid < init ? tid : visible - kTopK + tid);
        }
        return;
    }

    __shared__ SelectionStorage storage;
    score += row * stride;
    const int end = visible - local;
    int size = 0;
    Key cut = 0;  // Smaller than any legal key, including -inf.
    bool has_nan = false;
    for (int start = init; start < end; start += kTileSize) {
        Key keys[kItemsPerThread];
        unsigned hits = 0;
#pragma unroll
        for (int item = 0; item < kItemsPerThread; ++item) {
            const int id = start + item * kThreads + tid;
            if (id < end) {
                const uint32_t bits = __builtin_bit_cast(uint32_t, score[id]);
                const bool is_nan = (bits & 0x7fffffffu) > 0x7f800000u;
                has_nan |= is_nan;
                keys[item] = candidate_key(bits, id);
                if (!is_nan && keys[item] > cut) hits |= 1u << item;
            }
        }
        // size was below need + kCompactSlack, and the tile adds at most kTileSize.
        append_tile(storage, keys, hits, size, tid);
        if (size >= need + kCompactSlack) {
            cut = compact_pool(storage, size, need, tid);
            size = need;
        }
    }
    const auto nan_lanes = __ballot(has_nan);
    if (tid % kWaveSize == 0) storage.wave_counts[tid / kWaveSize] = nan_lanes != 0;
    __syncthreads();
    if (storage.wave_counts[0] || storage.wave_counts[1] ||
        storage.wave_counts[2] || storage.wave_counts[3]) {
        if (tid == 0) lengths[row] = -1;
        if (tid < kTopK) out[tid] = -1;
        return;
    }
    if (size > need) compact_pool(storage, size, need, tid);

    int id = tid;
    if (tid >= kTopK - local) {
        id = visible - kTopK + tid;
    } else if (tid >= init) {
        id = kIdMask ^ static_cast<uint32_t>(storage.pool[tid - init] & kIdMask);
    }
    store_sorted_ids(storage, id, tid, out);
    if (tid == 0) lengths[row] = kTopK;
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

    topk_kernel<<<rows, kThreads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        score.data_ptr<float>(), visible_blocks.data_ptr<int>(), score.size(1),
        static_cast<int>(init_blocks), static_cast<int>(local_blocks),
        indices.data_ptr<int>(), lengths.data_ptr<int>());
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
