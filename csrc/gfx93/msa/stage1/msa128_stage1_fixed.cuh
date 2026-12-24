#pragma once

#include "msa128_stage1_common.cuh"

// A rectangular page table lets the fixed-length kernels index work directly
// from the grid, including for Prefill. FixedQ is 0 for the original segmented
// path, -1 for fixed-length Prefill, 1 for Decode and 8 for Verify8.
struct Msa128FixedPlan {
    int width, stride, physical_pages, pages_per_group, pitch, q_len;
    bool interleave;
};

struct Msa128Work {
    int q_off, q_len, k_off, kv_len, page_off, qo_off, page_group, q_tile, pages_per_group;
};

template<int FixedQ>
__device__ __forceinline__ Msa128Work msa128_work(
        const int* meta, const int* prefix, int batch, Msa128FixedPlan plan) {
    if constexpr (FixedQ) {
        const int b = plan.interleave ? blockIdx.x : blockIdx.z;
        const int q = FixedQ > 0 ? FixedQ : plan.q_len;
        return {b * q, q, 0, plan.width * kPageSize, b * plan.stride,
                0, int(blockIdx.y), plan.interleave ? int(blockIdx.z) : int(blockIdx.x), plan.pages_per_group};
    } else {
        const int gid = blockIdx.x;
        const int b = find_batch(prefix, batch, gid);
        const int* r = meta + b * kMetaStride;
        const int local = gid - prefix[b];
        return {r[kMetaQOff], r[kMetaQLen], r[kMetaKOff], r[kMetaKvLen], r[kMetaPageOff],
                r[kMetaQoOff], local / r[kMetaNQTiles], local % r[kMetaNQTiles], r[kMetaPagesPerGroup]};
    }
}

template<int FixedQ>
__device__ __forceinline__ int64_t msa128_score_offset(
        int h, int q, int page, int width, int total_q, Msa128FixedPlan plan) {
    if constexpr (FixedQ) {
        // Store [ceil(total_q / pitch), 4, width, pitch]. Grouping adjacent
        // queries lets Top16 read adjacent rows without a separate transpose.
        const int grouped = q & -plan.pitch;
        return (int64_t(grouped) * 4 + h * plan.pitch) * plan.width + page * plan.pitch + q - grouped;
    }
    return (int64_t(h) * width + page) * total_q + q;
}

template<int FixedQ>
__device__ __forceinline__ void msa128_mask_page(
        float* scores, int total_q, int width, int q_off, int page, Msa128FixedPlan plan) {
    const int lane = threadIdx.x % kWarpSize;
    if (lane < FixedQ * 4) {
        const auto idx = msa128_score_offset<FixedQ>(lane % 4, q_off + lane / 4, page, width, total_q, plan);
        scores[idx] = -INFINITY;
    }
}

struct Msa128SelectParams {
    void* q;
    void* k;
    float* scores;
    const int* ends;
    const int* ids;
    const float* q_scale;
    const float* k_scale;
    int batch, q_len, padded;
    Msa128FixedPlan plan;

    dim3 grid(int queries_per_cta) const {
        const int tiles = (q_len + queries_per_cta - 1) / queries_per_cta;
        const int groups = (plan.width + plan.pages_per_group - 1) / plan.pages_per_group;
        return plan.interleave ? dim3(batch, groups, tiles) : dim3(tiles, groups, batch);
    }
};

void launch_msa128_select_fp8(const Msa128SelectParams& p, hipStream_t stream);
void launch_msa128_select_bf16(const Msa128SelectParams& p, hipStream_t stream);
void launch_msa128_select_prefill_fp8(const Msa128SelectParams& p, hipStream_t stream);
void launch_msa128_select_prefill_bf16(const Msa128SelectParams& p, hipStream_t stream);
