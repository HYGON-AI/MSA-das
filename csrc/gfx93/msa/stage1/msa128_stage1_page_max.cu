// MSA Stage1 page-max host entry: argument validation, work metadata, kernel dispatch.
// Kernels live in msa128_stage1_{prefill,decode}_{bf16,fp8}_<arch>.cu and are routed by
// msa128_stage1_dispatch.h.
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "api/msa128.h"
#include "msa128_stage1_fixed.cuh"
#include "gfx93/msa/stage2/msa128_stage2_launch.h"
#include "msa128_stage1_dispatch.h"

namespace {

constexpr int kMetadataChunkSize = 128;

struct Stage1PrefillMetadata {
    at::Tensor host;
    at::Tensor device;
    hipStream_t stream = nullptr;
};

at::Tensor upload_stage1_prefill_metadata(
    const at::Tensor& metadata, const at::Tensor& work_prefix,
    const at::Device& device, hipStream_t stream) {
    // Layers on the same stream can share an immutable work plan. The actual
    // Q/K values, page IDs and visible KV bounds are still passed per launch.
    thread_local std::array<Stage1PrefillMetadata, 8> cache;
    thread_local size_t next_slot = 0;
    const int64_t meta_count = metadata.numel();
    const int64_t work_count = work_prefix.numel();
    const auto* meta = metadata.data_ptr<int>();
    const auto* work = work_prefix.data_ptr<int>();

    for (const auto& entry : cache) {
        if (entry.stream != stream || !entry.device.defined() ||
            entry.device.device() != device ||
            entry.host.numel() != meta_count + work_count) {
            continue;
        }
        const auto* packed = entry.host.data_ptr<int>();
        if (std::memcmp(packed, meta, meta_count * sizeof(int)) == 0 &&
            std::memcmp(packed + meta_count, work, work_count * sizeof(int)) == 0) {
            return entry.device;
        }
    }

    auto host = torch::empty(
        {meta_count + work_count}, metadata.options().pinned_memory(true));
    auto* packed = host.data_ptr<int>();
    std::memcpy(packed, meta, meta_count * sizeof(int));
    std::memcpy(packed + meta_count, work, work_count * sizeof(int));
    auto uploaded = host.to(device, at::kInt, /*non_blocking=*/true);
    cache[next_slot] = {host, uploaded, stream};
    next_slot = (next_slot + 1) % cache.size();
    return uploaded;
}

struct Stage1MetadataChunk {
    int values[kMetadataChunkSize];
};

__global__ void write_stage1_metadata_chunk(
    Stage1MetadataChunk chunk, int* destination, int64_t offset, int count) {
    const int index = threadIdx.x;
    if (index < count) destination[offset + index] = chunk.values[index];
}

bool stage1_stream_is_capturing(hipStream_t stream) {
    hipStreamCaptureStatus status;
    const auto error = hipStreamIsCapturing(stream, &status);
    TORCH_CHECK(error == hipSuccess, "Cannot query Stage1 stream: ", hipGetErrorString(error));
    return status != hipStreamCaptureStatusNone;
}

at::Tensor stage1_int_tensor_to_device(
    const at::Tensor& tensor, const at::Device& device, hipStream_t stream) {
    TORCH_CHECK(tensor.device().is_cpu() || tensor.device() == device,
                "Stage1 metadata must be on CPU or the same device as q");
    auto source = tensor.to(at::kInt).contiguous();
    if (source.is_cuda()) return source;
    if (!stage1_stream_is_capturing(stream)) return source.to(device);
    auto destination = torch::empty(source.sizes(), source.options().device(device));
    const auto* values = source.data_ptr<int>();
    for (int64_t offset = 0; offset < source.numel(); offset += kMetadataChunkSize) {
        Stage1MetadataChunk chunk{};
        const int count = static_cast<int>(
            std::min<int64_t>(kMetadataChunkSize, source.numel() - offset));
        std::copy_n(values + offset, count, chunk.values);
        write_stage1_metadata_chunk<<<1, kMetadataChunkSize, 0, stream>>>(
            chunk, destination.data_ptr<int>(), offset, count);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "Stage1 metadata upload failed: ", hipGetErrorString(error));
    return destination;
}

__global__ void update_stage1_offsets(int* metadata, const int* offsets, int batch_size) {
    const int request = blockIdx.x * blockDim.x + threadIdx.x;
    if (request < batch_size) metadata[request * kMetaStride + kMetaQoOff] = offsets[request];
}

int stage1_fill_blocks(int64_t vectors) {
    return static_cast<int>(std::min<int64_t>(65535, (vectors + kNumThreads - 1) / kNumThreads));
}

// The score stride is padded to 128 pages. Block zero builds the work
// plan while the remaining blocks initialize independent float4 slots.
__device__ __forceinline__ void fill_stage1_scores(float* scores, int64_t vectors) {
    const int64_t i = static_cast<int64_t>(blockIdx.x - 1) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x - 1) * blockDim.x;
    for (int64_t j = i; j < vectors; j += stride)
        reinterpret_cast<float4*>(scores)[j] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
}

constexpr int kInlineRequests = 32;
struct InlinePlan {
    int values[kInlineRequests * (kMetaStride + 1) + 1];
};

__global__ void initialize_static_stage1(
    float* scores, int64_t vectors, int* plan, InlinePlan input, int count) {
    if (blockIdx.x != 0) {
        fill_stage1_scores(scores, vectors);
        return;
    }
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        plan[i] = input.values[i];
}

__global__ void prepare_stage1_bounded_metadata(
    float* scores, int64_t vectors,
    const int* query_lengths, const int* kv_lengths, const int* query_offsets,
    int* metadata, int* work_prefix, int batch_size, int total_q, int kv_capacity,
    int64_t page_capacity, int max_kv_len, int query_group_size, int pages_per_group,
    int64_t query_offset, bool causal, bool paged, bool have_k_end) {
    if (blockIdx.x != 0) {
        fill_stage1_scores(scores, vectors);
        return;
    }
    // One wave scans 64 requests per iteration. The last lane carries
    // each prefix across iterations, including empty requests.
    if (threadIdx.x >= kWarpSize) return;
    const int lane = threadIdx.x;
    int64_t q_base = 0, k_base = 0, page_base = 0, work_base = 0;
    if (lane == 0) work_prefix[0] = 0;
    for (int base = 0; base < batch_size; base += kWarpSize) {
        const int request = base + lane;
        const bool valid = request < batch_size;
        const int q = valid ? (query_lengths ? query_lengths[request] : total_q) : 0;
        const int k = valid ? (kv_lengths ? kv_lengths[request] : kv_capacity) : 0;
        if (__any(q < 0 || k < 0 || k > max_kv_len)) {
            __builtin_trap();
            return;
        }
        const int pages = k > 0 ? (k - 1) / kPageSize + 1 : 0;
        const int tiles = q > 0 ? (q - 1) / query_group_size + 1 : 0;
        const int groups = (pages + pages_per_group - 1) / pages_per_group;
        // Issue the four independent shuffles together at each step.
        // A single request needs no scan, and short batches stop early.
        int64_t q_end = q, k_end = k, page_end = pages;
        int64_t work_end = static_cast<int64_t>(tiles) * groups;
        #pragma unroll 1
        for (int d = 1; d < min(kWarpSize, batch_size); d *= 2) {
            const int64_t dq = __shfl_up(q_end, d, kWarpSize);
            const int64_t dk = __shfl_up(k_end, d, kWarpSize);
            const int64_t dp = __shfl_up(page_end, d, kWarpSize);
            const int64_t dw = __shfl_up(work_end, d, kWarpSize);
            if (lane >= d) {
                q_end += dq;
                k_end += dk;
                page_end += dp;
                work_end += dw;
            }
        }
        q_end += q_base;
        k_end += k_base;
        page_end += page_base;
        work_end += work_base;
        if (__any(q_end > total_q || (!paged && k_end > kv_capacity) ||
                  (paged && page_end > page_capacity) || page_end > std::numeric_limits<int>::max() ||
                  work_end > std::numeric_limits<int>::max())) {
            __builtin_trap();
            return;
        }
        if (valid) {
            int* row = metadata + request * kMetaStride;
            #pragma unroll
            for (int i = kMetaPagesPerGroup + 1; i < kMetaStride; ++i) row[i] = 0;
            row[kMetaQOff] = static_cast<int>(q_end - q);
            row[kMetaQLen] = q;
            row[kMetaKOff] = paged ? 0 : static_cast<int>(k_end - k);
            row[kMetaKvLen] = k;
            row[kMetaPageOff] = static_cast<int>(page_end - pages);
            row[kMetaNPages] = pages;
            row[kMetaNQTiles] = tiles;
            row[kMetaNPageGroups] = groups;
            row[kMetaPagesPerGroup] = pages_per_group;
            const int default_offset = query_offset >= 0 && batch_size == 1
                ? static_cast<int>(query_offset) : max(0, k - q);
            row[kMetaQoOff] = have_k_end ? 0 :
                (query_offsets ? query_offsets[request] : (causal ? default_offset : k));
            work_prefix[request + 1] = static_cast<int>(work_end);
        }
        q_base = __shfl(q_end, kWarpSize - 1);
        k_base = __shfl(k_end, kWarpSize - 1);
        page_base = __shfl(page_end, kWarpSize - 1);
        work_base = __shfl(work_end, kWarpSize - 1);
    }
}

int align_max_k_tiles(int max_kv_len) {
    if (max_kv_len <= 0) {
        return 0;
    }
    const int tiles = (max_kv_len + kPageSize - 1) / kPageSize;
    return ((tiles + kPageSize - 1) / kPageSize) * kPageSize;
}

}  // namespace

at::Tensor msa128_stage1_page_max(
    const at::Tensor& q,
    const at::Tensor& k,
    const std::optional<at::Tensor>& k_end,
    bool causal,
    int64_t qo_offset,
    const std::optional<at::Tensor>& qo_segment_lens,
    const std::optional<at::Tensor>& kv_segment_lens,
    const std::optional<at::Tensor>& qo_offset_tensor,
    const std::optional<at::Tensor>& kv_indices,
    int64_t max_kv_len,
    const std::optional<at::Tensor>& q_scale,
    const std::optional<at::Tensor>& k_scale,
    bool is_prefill,
    bool is_decode,
    bool is_verify) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda(), "q and k must be CUDA tensors");
    const bool is_fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    if (is_fp8) {
        TORCH_CHECK(k.scalar_type() == at::kFloat8_e4m3fn, "fp8 Stage1 requires q and k both float8_e4m3fn");
        TORCH_CHECK(q_scale.has_value() && q_scale->defined() && k_scale.has_value() && k_scale->defined(),
                    "fp8 Stage1 requires q_scale and k_scale");
        for (const at::Tensor* s : {&*q_scale, &*k_scale}) {
            TORCH_CHECK(s->is_cuda() && s->device() == q.device() && s->scalar_type() == at::kFloat &&
                        s->numel() == 1 && s->is_contiguous(),
                        "q_scale / k_scale must be contiguous fp32 device tensors with one element");
        }
        TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 128 == 0,
                    "fp8 Stage1 requires q.data_ptr() 128B aligned (MLS)");
    } else {
        TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16 or float8_e4m3fn");
        TORCH_CHECK(k.scalar_type() == at::kBFloat16, "k must be bfloat16");
        TORCH_CHECK(!q_scale.has_value() && !k_scale.has_value(), "q_scale / k_scale are fp8-only");
    }
    TORCH_CHECK(q.dim() == 3 && q.size(2) == kHeadDim, "q must be [total_q, Hq, 128]");
    TORCH_CHECK(q.device() == k.device(), "q and k must be on the same device");
    TORCH_CHECK(q.size(0) <= std::numeric_limits<int>::max(), "Q length exceeds int32");
    TORCH_CHECK(max_kv_len >= -1 && max_kv_len <= std::numeric_limits<int>::max() - kPageSize,
                "max_kv_len must be -1 or a nonnegative int32 token capacity");
    TORCH_CHECK(qo_offset >= std::numeric_limits<int>::min() &&
                qo_offset <= std::numeric_limits<int>::max(), "qo_offset exceeds int32");

    c10::cuda::CUDAGuard device_guard{q.device()};
    const auto stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());
    const at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    at::Tensor k_c = k.is_contiguous() ? k : k.contiguous();
    const bool is_paged = k_c.dim() == 4;
    if (is_paged) {
        TORCH_CHECK(k_c.size(2) == kPageSize && k_c.size(3) == kHeadDim,
                    "paged k must be [pages, Hkv, 128, 128]");
        TORCH_CHECK(kv_indices.has_value() && kv_indices->defined(),
                    "paged k requires kv_indices");
    } else {
        TORCH_CHECK(k_c.dim() == 2 || k_c.dim() == 3,
                    "k must be [kv_len, 128], [kv_len, Hkv, 128], or paged 4D");
        TORCH_CHECK(k_c.size(-1) == kHeadDim, "k headdim must be 128");
        if (k_c.dim() == 2) {
            k_c = k_c.unsqueeze(1);
        }
        TORCH_CHECK(!kv_indices.has_value() || !kv_indices->defined(),
                    "kv_indices is only valid with paged 4D k");
    }

    const int M = static_cast<int>(q_c.size(0));
    const int Hq = static_cast<int>(q_c.size(1));
    // The arch macros are only defined in the device pass, so the decision has
    // to be made from the actual device at runtime.
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const Stage1Arch arch = stage1_arch_from_name(prop != nullptr ? prop->gcnArchName : "");
    const Stage1Phase stage1_phase = stage1_phase_from_flags(is_prefill, is_decode, is_verify);
    const int Hkv = static_cast<int>(k_c.size(1));
    TORCH_CHECK(Hq > 0 && Hq <= 64, "Hq must be in 1..64, got ", Hq);
    TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be divisible by Hkv");

    if (is_fp8) {
        const int qph = Hq / Hkv;
        TORCH_CHECK(Hkv == 1 || qph % 16 == 0,
                    "fp8 Stage1 loads Q as 16 contiguous rows: needs Hkv == 1 or Hq/Hkv % 16 == 0");
        TORCH_CHECK(qph <= kPrefillBlockM, "fp8 Stage1 requires Hq/Hkv <= ", kPrefillBlockM);
        TORCH_CHECK(k.dim() == 4 ? true : k.stride(-1) == 1, "fp8 Stage1 requires k last dim contiguous");
    }
    const Stage1Selection sel = select_stage1(
        arch, is_fp8 ? Stage1Dtype::kFp8 : Stage1Dtype::kBf16, stage1_phase, Hq, Hkv);
    if (sel.kernel == Stage1Kernel::kDecodeBf16V3) {
        TORCH_CHECK(Hq / Hkv <= kDecodeBlockM, "decode_v3 requires Hq/Hkv <= ", kDecodeBlockM);
    }
    const int block_m = sel.block_m;
    const int query_group = block_m / (Hq / Hkv);
    TORCH_CHECK(query_group > 0, "Selected Stage1 kernel requires Hq/Hkv <= its query tile size");
    int pages_per_group = sel.pages_per_group;
    const int num_cus = prop != nullptr ? prop->multiProcessorCount : 0;
    const float* q_scale_ptr = is_fp8 ? q_scale->data_ptr<float>() : nullptr;
    const float* k_scale_ptr = is_fp8 ? k_scale->data_ptr<float>() : nullptr;

    at::Tensor ke_all;
    const bool have_k_end = k_end.has_value() && k_end->defined();
    if (have_k_end) {
        TORCH_CHECK(k_end->device() == q.device() && k_end->scalar_type() == at::kInt);
        TORCH_CHECK(k_end->numel() == M);
        ke_all = k_end->is_contiguous() ? *k_end : k_end->contiguous();
    }
    at::Tensor kvi;
    if (is_paged) {
        TORCH_CHECK(kv_indices->device() == q.device() && kv_indices->scalar_type() == at::kInt);
        kvi = kv_indices->is_contiguous() ? *kv_indices : kv_indices->contiguous();
    }

    if (max_kv_len >= 0) {
        const bool have_lengths = qo_segment_lens.has_value() && qo_segment_lens->defined();
        TORCH_CHECK(have_lengths == (kv_segment_lens.has_value() && kv_segment_lens->defined()),
                    "qo_segment_lens and kv_segment_lens must be provided together");
        TORCH_CHECK(!is_paged || have_lengths, "paged k requires segment lengths");
        const int64_t batch_size = have_lengths ? qo_segment_lens->numel() : 1;
        TORCH_CHECK(batch_size > 0 && batch_size <= std::numeric_limits<int>::max() / kMetaStride,
                    "Invalid Stage1 batch size");
        TORCH_CHECK(!have_lengths || kv_segment_lens->numel() == batch_size,
                    "Segment length tensors must have the same number of entries");
        TORCH_CHECK(k_c.size(0) <= std::numeric_limits<int>::max(), "K capacity exceeds int32");
        TORCH_CHECK(have_lengths || k_c.size(0) <= max_kv_len,
                    "max_kv_len must cover the inferred K length");
        const int batch = static_cast<int>(batch_size);
        const int max_k_tiles = align_max_k_tiles(static_cast<int>(max_kv_len));
        auto scores = torch::empty({Hq, max_k_tiles, M}, q_c.options().dtype(at::kFloat));
        if (M == 0 || max_k_tiles == 0) return scores;
        at::Tensor query_lengths;
        at::Tensor kv_lengths;
        at::Tensor query_offsets;
        if (have_lengths) {
            query_lengths = stage1_int_tensor_to_device(*qo_segment_lens, q.device(), stream);
            kv_lengths = stage1_int_tensor_to_device(*kv_segment_lens, q.device(), stream);
        }
        if (qo_offset_tensor.has_value() && qo_offset_tensor->defined()) {
            TORCH_CHECK(qo_offset_tensor->numel() == batch, "qo_offset must be [batch]");
            query_offsets = stage1_int_tensor_to_device(*qo_offset_tensor, q.device(), stream);
        }
        auto metadata = torch::empty({batch, kMetaStride}, q_c.options().dtype(at::kInt));
        auto work_prefix = torch::empty({batch + 1}, q_c.options().dtype(at::kInt));
        if (sel.auto_pages) {
            // Lengths may live on the GPU here, so size the choice by the launch capacity.
            const int64_t cap_pages = (static_cast<int64_t>(max_kv_len) + kPageSize - 1) / kPageSize;
            const int64_t q_tiles = (static_cast<int64_t>(M) + query_group - 1) / query_group + batch - 1;
            pages_per_group = stage1_choose_pages(sel, num_cus, [&](int p) {
                return q_tiles * ((cap_pages + p - 1) / p) * Hkv;
            });
        }
        const int64_t page_groups = ((max_kv_len + kPageSize - 1) / kPageSize +
                                    pages_per_group - 1) / pages_per_group;
        const int64_t query_tiles = (static_cast<int64_t>(M) + query_group - 1) / query_group + batch - 1;
        const int64_t work_capacity = query_tiles * page_groups;
        TORCH_CHECK(work_capacity <= std::numeric_limits<int>::max(), "Stage1 work capacity exceeds int32");
        const int64_t vectors = scores.numel() / 4;
        const int blocks = stage1_fill_blocks(vectors);
        prepare_stage1_bounded_metadata<<<blocks + 1, kNumThreads, 0, stream>>>(
            scores.data_ptr<float>(), vectors,
            query_lengths.defined() ? query_lengths.data_ptr<int>() : nullptr,
            kv_lengths.defined() ? kv_lengths.data_ptr<int>() : nullptr,
            query_offsets.defined() ? query_offsets.data_ptr<int>() : nullptr,
            metadata.data_ptr<int>(), work_prefix.data_ptr<int>(), batch, M,
            static_cast<int>(k_c.size(0)), is_paged ? kvi.numel() : 0,
            static_cast<int>(max_kv_len), query_group, pages_per_group,
            qo_offset, causal, is_paged, have_k_end);
        const auto error = hipGetLastError();
        TORCH_CHECK(error == hipSuccess, "Stage1 metadata preparation failed: ", hipGetErrorString(error));
        dispatch_msa128_stage1(sel, q_c.data_ptr(), k_c.data_ptr(), scores.data_ptr<float>(),
            have_k_end ? reinterpret_cast<const uint32_t*>(ke_all.data_ptr()) : nullptr,
            is_paged ? kvi.data_ptr<int>() : nullptr, metadata.data_ptr<int>(),
            work_prefix.data_ptr<int>(), batch, static_cast<int>(work_capacity), Hq, Hkv, M,
            max_k_tiles, false, stream, q_scale_ptr, k_scale_ptr);
        return scores;
    }

    std::vector<int> qo_lens;
    std::vector<int> kv_lens;
    if (qo_segment_lens.has_value() && qo_segment_lens->defined()) {
        TORCH_CHECK(kv_segment_lens.has_value() && kv_segment_lens->defined(),
                    "kv_segment_lens required with qo_segment_lens");
        TORCH_CHECK(!stage1_stream_is_capturing(stream) ||
                    (qo_segment_lens->device().is_cpu() && kv_segment_lens->device().is_cpu()),
                    "CUDA segment lengths require max_kv_len during Stage1 graph capture");
        auto qo_cpu = qo_segment_lens->to(at::kCPU).contiguous().to(at::kInt);
        auto kv_cpu = kv_segment_lens->to(at::kCPU).contiguous().to(at::kInt);
        TORCH_CHECK(qo_cpu.numel() == kv_cpu.numel() && qo_cpu.numel() >= 1);
        const int B = static_cast<int>(qo_cpu.numel());
        const int* qp = qo_cpu.data_ptr<int>();
        const int* kp = kv_cpu.data_ptr<int>();
        int q_sum = 0;
        int k_sum = 0;
        int page_sum = 0;
        for (int b = 0; b < B; ++b) {
            TORCH_CHECK(qp[b] >= 0 && kp[b] >= 0);
            qo_lens.push_back(qp[b]);
            kv_lens.push_back(kp[b]);
            q_sum += qp[b];
            k_sum += kp[b];
            page_sum += (kp[b] + kPageSize - 1) / kPageSize;
        }
        TORCH_CHECK(q_sum == M, "sum(qo_segment_lens) must equal q.shape[0]");
        if (!is_paged) {
            TORCH_CHECK(k_sum == static_cast<int>(k_c.size(0)),
                        "sum(kv_segment_lens) must equal k.shape[0]");
        } else {
            TORCH_CHECK(kv_indices->numel() == page_sum,
                        "kv_indices length must equal sum(ceil(kv_len/128))");
        }
    } else {
        TORCH_CHECK(!is_paged, "paged k requires qo_segment_lens / kv_segment_lens");
        qo_lens.push_back(M);
        kv_lens.push_back(static_cast<int>(k_c.size(0)));
    }

    const int B = static_cast<int>(qo_lens.size());
    int max_kv = 0;
    for (int n : kv_lens) {
        max_kv = std::max(max_kv, n);
    }
    const int max_k_tiles = align_max_k_tiles(max_kv);
    auto scores = torch::empty({Hq, max_k_tiles, M}, q_c.options().dtype(at::kFloat));
    if (M == 0 || max_k_tiles == 0) {
        return scores;
    }

    at::Tensor qo_off;
    at::Tensor qo_off_gpu;
    if (qo_offset_tensor.has_value() && qo_offset_tensor->defined()) {
        TORCH_CHECK(qo_offset_tensor->numel() == B, "qo_offset must be [batch]");
        if (qo_offset_tensor->is_cuda()) {
            qo_off_gpu = stage1_int_tensor_to_device(*qo_offset_tensor, q.device(), stream);
            qo_off = torch::zeros({B}, torch::TensorOptions().dtype(at::kInt).device(at::kCPU));
        } else {
            qo_off = qo_offset_tensor->to(at::kCPU).contiguous().to(at::kInt);
        }
    } else {
        qo_off = torch::empty({B}, torch::TensorOptions().dtype(at::kInt).device(at::kCPU));
        auto* op = qo_off.data_ptr<int>();
        for (int b = 0; b < B; ++b) {
            if (causal) {
                if (qo_offset >= 0 && B == 1) {
                    op[b] = static_cast<int>(qo_offset);
                } else {
                    op[b] = std::max(0, kv_lens[b] - qo_lens[b]);
                }
            } else {
                op[b] = kv_lens[b];
            }
        }
    }
    const int* qo_off_p = qo_off.data_ptr<int>();

    if (sel.auto_pages) {
        pages_per_group = stage1_choose_pages(sel, num_cus, [&](int p) {
            int64_t ctas = 0;
            for (int b = 0; b < B; ++b) {
                const int64_t tiles = (qo_lens[b] + query_group - 1) / query_group;
                const int64_t pages = (kv_lens[b] + kPageSize - 1) / kPageSize;
                ctas += tiles * ((pages + p - 1) / p) * Hkv;
            }
            return ctas;
        });
    }

    auto meta_cpu = torch::zeros({B, kMetaStride}, torch::kInt);
    auto work_cpu = torch::empty({B + 1}, torch::kInt);
    int* mp = meta_cpu.data_ptr<int>();
    int* wp = work_cpu.data_ptr<int>();
    wp[0] = 0;
    int q_off_acc = 0;
    int k_off_acc = 0;
    int page_off_acc = 0;
    for (int b = 0; b < B; ++b) {
        const int qo_len = qo_lens[b];
        const int kv_len = kv_lens[b];
        const int n_pages = (kv_len + kPageSize - 1) / kPageSize;
        const int group_m = query_group;
        const int group_n = pages_per_group * kPageSize;
        const int n_q_tiles = (qo_len + group_m - 1) / group_m;
        const int n_page_groups = (n_pages * kPageSize + group_n - 1) / group_n;
        int* row = mp + b * kMetaStride;
        row[kMetaQOff] = q_off_acc;
        row[kMetaQLen] = qo_len;
        row[kMetaKOff] = k_off_acc;
        row[kMetaKvLen] = kv_len;
        row[kMetaPageOff] = page_off_acc;
        row[kMetaNPages] = n_pages;
        row[kMetaNQTiles] = n_q_tiles;
        row[kMetaQoOff] = have_k_end ? 0 : qo_off_p[b];
        row[kMetaNPageGroups] = n_page_groups;
        row[kMetaPagesPerGroup] = pages_per_group;
        const int work_b = (qo_len > 0) ? n_page_groups * n_q_tiles : 0;
        TORCH_CHECK(static_cast<int64_t>(wp[b]) + work_b <= std::numeric_limits<int>::max());
        wp[b + 1] = wp[b] + work_b;
        q_off_acc += qo_len;
        if (!is_paged) {
            k_off_acc += kv_len;
        }
        page_off_acc += n_pages;
    }
    const int total_work = wp[B];
    // Pair only immutable CPU-known layouts. Live GPU-length/capacity graphs
    // retain the single-request BM64 path above; never cache or read them on CPU.
    bool batch_pair = sel.is_v6_pair && is_paged &&
        have_k_end && (B == 6 || B == 8) && wp[1] > 0;
    for (int b = 0; batch_pair && b < B; ++b) {
        batch_pair = qo_lens[b] == 8 && kv_lens[b] == kv_lens[0] &&
            wp[b + 1] - wp[b] == wp[1];
    }

    const char* reuse_metadata = std::getenv("FLASH_MLA_STAGE1_PREFILL_ASYNC_H2D");
    const bool use_cached_prefill_metadata =
        is_prefill && is_fp8 && is_paged && have_k_end && arch == Stage1Arch::kGfx938 &&
        reuse_metadata && std::strcmp(reuse_metadata, "1") == 0 &&
        !stage1_stream_is_capturing(stream);
    at::Tensor meta_gpu;
    at::Tensor work_gpu;
    int* meta_ptr;
    const int* work_ptr;
    const int64_t vectors = scores.numel() / 4;
    const int blocks = stage1_fill_blocks(vectors);
    const bool inline_plan = B <= kInlineRequests && !use_cached_prefill_metadata;
    if (!inline_plan) scores.fill_(-std::numeric_limits<float>::infinity());
    if (inline_plan) {
        // Pass CPU-known lengths by value, including during Graph capture.
        InlinePlan plan{};
        const int entries = B * kMetaStride;
        const int count = entries + B + 1;
        std::copy_n(mp, entries, plan.values);
        std::copy_n(wp, B + 1, plan.values + entries);
        meta_gpu = torch::empty({count}, q_c.options().dtype(at::kInt));
        meta_ptr = meta_gpu.data_ptr<int>();
        work_ptr = meta_ptr + entries;
        initialize_static_stage1<<<blocks + 1, kNumThreads, 0, stream>>>(
            scores.data_ptr<float>(), vectors, meta_ptr, plan, count);
        const auto error = hipGetLastError();
        TORCH_CHECK(error == hipSuccess, "Stage1 plan initialization failed: ", hipGetErrorString(error));
    } else if (use_cached_prefill_metadata) {
        meta_gpu = upload_stage1_prefill_metadata(meta_cpu, work_cpu, q.device(), stream);
        meta_ptr = meta_gpu.data_ptr<int>();
        work_ptr = meta_ptr + meta_cpu.numel();
        // Preserve the ordering of the blocking uploads at the Stage 1 launch.
        const auto error = hipStreamSynchronize(stream);
        TORCH_CHECK(error == hipSuccess, "Stage1 metadata wait failed: ", hipGetErrorString(error));
    } else {
        meta_gpu = stage1_int_tensor_to_device(meta_cpu, q.device(), stream);
        work_gpu = stage1_int_tensor_to_device(work_cpu, q.device(), stream);
        meta_ptr = meta_gpu.data_ptr<int>();
        work_ptr = work_gpu.data_ptr<int>();
    }
    if (qo_off_gpu.defined() && !have_k_end) {
        update_stage1_offsets<<<(B + kNumThreads - 1) / kNumThreads, kNumThreads, 0, stream>>>(
            meta_ptr, qo_off_gpu.data_ptr<int>(), B);
        const auto error = hipGetLastError();
        TORCH_CHECK(error == hipSuccess, "Stage1 offset update failed: ", hipGetErrorString(error));
    }
    dispatch_msa128_stage1(sel, q_c.data_ptr(), k_c.data_ptr(), scores.data_ptr<float>(),
        have_k_end ? reinterpret_cast<const uint32_t*>(ke_all.data_ptr()) : nullptr,
        is_paged ? kvi.data_ptr<int>() : nullptr, meta_ptr,
        work_ptr, B, batch_pair ? total_work / 2 : total_work, Hq, Hkv, M,
        max_k_tiles, batch_pair, stream, q_scale_ptr, k_scale_ptr);
    return scores;
}

namespace {

int fixed_pages_per_group(int batch, int q_len, int pages, bool fp8, int cus) {
    const bool decode = q_len == 1 || q_len == 8;
    if (decode && fp8) {
        // Each CTA has four waves and uses 16 KiB LDS. Fill a whole
        // number of rounds at four CTAs per CU, with at most 64 pages
        // per CTA. Round the group size up to one page per wave.
        constexpr int max_pages = 64;
        const int slots = 4 * cus;
        const int blocks = batch * ((pages + max_pages - 1) / max_pages);
        const int rounds = (blocks + slots - 1) / slots;
        const int groups = rounds * slots / batch;
        return 4 * ((pages + 4 * groups - 1) / (4 * groups));
    }
    const auto sel = decode
        ? stage1_detail::make(Stage1Kernel::kDecodeBf16V2, kDecodeV2BlockM, kDecodeV2Pages)
        : stage1_detail::make(fp8 ? Stage1Kernel::kPrefillFp8V8 : Stage1Kernel::kPrefillBf16V10,
                              kPrefillBlockM, kPrefillPages);
    const int tiles = (q_len * 4 + sel.block_m - 1) / sel.block_m;
    return stage1_choose_pages(sel, cus, [&](int n) {
        return int64_t(batch) * tiles * ((pages + n - 1) / n);
    });
}

}  // namespace

at::Tensor msa128_select_pages(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& page_table,
    const at::Tensor& k_end, int64_t num_valid_pages, int64_t force_begin_blocks,
    int64_t force_end_blocks, const std::optional<at::Tensor>& q_scale,
    const std::optional<at::Tensor>& k_scale) {
    TORCH_CHECK(q.is_cuda() && q.device() == k.device() && q.device() == page_table.device() &&
                    q.device() == k_end.device(), "MSA index inputs must share a GPU");
    c10::cuda::CUDAGuard guard{q.device()};
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(stage1_arch_from_name(prop->gcnArchName) == Stage1Arch::kGfx938,
                "MSA fixed page selection requires gfx938");
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(q.dim() == 4 && q.size(0) > 0 && q.size(0) <= 65535 && q.size(1) > 0 &&
                    q.size(2) == 4 && q.size(3) == 128 && q.numel() <= INT_MAX / 2,
                "Expected index Q [batch, q, 4, 128]");
    TORCH_CHECK(k.dim() == 4 && k.size(0) > 0 && k.size(0) <= INT_MAX &&
                    k.size(1) == 1 && k.size(2) == 128 && k.size(3) == 128,
                "Expected index K [pages, 1, 128, 128]");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && q.dtype() == k.dtype() &&
                    (fp8 || q.scalar_type() == at::kBFloat16) &&
                    reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0,
                "MSA index Q/K must be contiguous, 16-byte aligned BF16 or FP8 E4M3FN");
    for (const auto* scale : {&q_scale, &k_scale}) {
        TORCH_CHECK(fp8 ? (*scale && (*scale)->device() == q.device() &&
                                  (*scale)->scalar_type() == at::kFloat && (*scale)->numel() == 1)
                        : !*scale,
                    "Only FP8 selection needs q_scale and k_scale float32 GPU scalars");
    }
    const int b = q.size(0), nq = q.size(1);
    TORCH_CHECK(k_end.dim() == 1 && k_end.numel() == b * nq && k_end.scalar_type() == at::kInt &&
                    k_end.is_contiguous(), "Expected contiguous int32 k_end[batch * q]");
    TORCH_CHECK(page_table.dim() == 2 && page_table.size(0) == b && page_table.size(1) > 0 &&
                    page_table.size(1) <= 12160 && page_table.stride(1) == 1 &&
                    page_table.stride(0) <= INT_MAX / b && page_table.scalar_type() == at::kInt,
                "Expected an int32 [batch, pages] table with contiguous rows");
    const int pages = page_table.size(1);
    const int padded = align_max_k_tiles(pages * kPageSize);
    if (num_valid_pages <= 0) num_valid_pages = pages;
    TORCH_CHECK(num_valid_pages <= padded && force_begin_blocks >= 0 && force_begin_blocks <= 16 &&
                    force_end_blocks >= 0 && force_end_blocks <= 16 - force_begin_blocks,
                "Invalid page count or forced blocks");
    const bool prefill = nq != 1 && nq != 8;
    const auto stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());
    const int group = fixed_pages_per_group(b, nq, pages, fp8, prop->multiProcessorCount);
    const bool interleave = !prefill && fp8;
    // Top16 groups eight queries for medium widths. Wider tables use the
    // per-row kernel, which benefits from a smaller stride.
    const int pitch = prefill ? (padded > 2048 ? 4 : 8) : (nq == 1 && b < 8 ? 1 : 8);
    const int score_rows = (b * nq + pitch - 1) / pitch * pitch;
    TORCH_CHECK(4LL * pages * score_rows <= INT_MAX, "MSA grouped score workspace is too large");
    auto out = at::empty({b * nq, 4, 16}, q.options().dtype(at::kInt));
    // All physical candidates fit in Top16. k_end and invalid mappings
    // are applied inside attention, just as they are in explicit Expand.
    if (pages <= 16 && num_valid_pages <= 16) {
        msa128_select_top16(nullptr, nullptr, out.data_ptr<int>(), padded, b * nq, num_valid_pages,
                           force_begin_blocks, force_end_blocks, pages, pitch, stream);
        return out;
    }
    auto scores = at::empty({4, pages, score_rows}, q.options().dtype(at::kFloat));
    Msa128SelectParams p{q.data_ptr(), k.data_ptr(), scores.data_ptr<float>(),
        k_end.data_ptr<int>(), page_table.data_ptr<int>(),
        fp8 ? q_scale->data_ptr<float>() : nullptr, fp8 ? k_scale->data_ptr<float>() : nullptr,
        b, nq, padded, {pages, int(page_table.stride(0)), int(k.size(0)), group, pitch, nq, interleave}};
    if (prefill) {
        if (fp8) launch_msa128_select_prefill_fp8(p, stream);
        else launch_msa128_select_prefill_bf16(p, stream);
    } else {
        if (fp8) launch_msa128_select_fp8(p, stream);
        else launch_msa128_select_bf16(p, stream);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "MSA fixed page score launch failed");
    msa128_select_top16(p.scores, p.ends, out.data_ptr<int>(), padded, b * nq, num_valid_pages,
                       force_begin_blocks, force_end_blocks, pages, pitch, stream);
    return out;
}
