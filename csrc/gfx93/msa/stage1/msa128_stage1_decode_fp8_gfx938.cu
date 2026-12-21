// MSA Stage1 page-max, DECODE FP8 (e4m3) Q/K, gfx938 (MLS). MSA_STAGE1_DECODE_FP8_KERNEL=v1.
//
// BlockM = kFp8DecodeBlockM, adaptive pages/CTA, four independent warps (one wave each).
// FP8 operands/column mapping match prefill compute_group<TilesM> in
// msa128_stage1_prefill_fp8_gfx938.cu. Each wave stages 32 tokens x 128 bytes (two MLS loads)
// in private LDS; Q staging reuses that memory before K. No block-wide barriers are needed.
//
// kGroupTokens / kSlotBytes / kKRearrangeBit mirror the fp8 MLS tile layout defined in
// msa128_stage1_prefill_fp8_gfx938.cu; keep them in sync if that layout ever changes.

#include <cstdint>
#include <limits>

#include <hip/hip_runtime.h>

#include <torch/extension.h>

#include "msa128_stage1_common.cuh"
#include "msa128_stage1_launch.h"

#include "intrinsic_mls_ds_b8.h"

namespace {

constexpr int kGroupTokens = 32;             // tokens per MMA group
constexpr int kSlotBytes = 32 * 64;          // 32 tokens x 64B (half head-dim)
constexpr uint32_t kKRearrangeBit = 0x40000u;

#if defined(__gfx938__)

constexpr int kDecodeFp8TilesM = kFp8DecodeBlockM / kMmaM;

template<bool Full>
__device__ __forceinline__ void compute_decode_group(
    const union_vec16_fp8 (&q_reg)[kDecodeFp8TilesM][2],
    const union_vec16_fp8 (&k_regs)[2][2],
    float (&head_max)[kDecodeFp8TilesM],
    const uint32_t (&bnd_reg)[kDecodeFp8TilesM],
    int col0, int kv_len, int lane) {
    vec4_fp32 C[2][kDecodeFp8TilesM];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int m = 0; m < kDecodeFp8TilesM; ++m) {
            C[n][m] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int m = 0; m < kDecodeFp8TilesM; ++m) {
                    C[n][m] = mmac_4interleave_b8<int8_t, float>(
                        q_reg[m][h].i8x8[kk], k_regs[h][n].i8x8[kk], C[n][m]);
                }
            }
        }
    }

    // Full-visible group: plain fmax. Fully masked: skip. Edge (page tail / causal): per column.
    const int col_lane = col0 + ((lane >> 4) << 3);
    #pragma unroll
    for (int m = 0; m < kDecodeFp8TilesM; ++m) {
        const uint32_t bnd = bnd_reg[m];
        const uint32_t lim =
            bnd < static_cast<uint32_t>(kv_len) ? bnd : static_cast<uint32_t>(kv_len);
        if (Full || col0 + kGroupTokens <= static_cast<int>(lim)) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    head_max[m] = fmaxf(head_max[m], C[n][m][j]);
                }
            }
        } else if (col0 < static_cast<int>(lim)) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = col_lane + n * 4 + j;
                    if (static_cast<uint32_t>(col) < lim) {
                        head_max[m] = fmaxf(head_max[m], C[n][m][j]);
                    }
                }
            }
        }
    }
}

template<bool Verify>
__global__ void __launch_bounds__(kNumThreads, 2)
msa128_stage1_page_max_decode_fp8(
    const uint8_t* A_data, const uint8_t* B_data, float* D_data,
    const uint32_t* KE, const int* page_ids, const int* meta, const int* work_prefix,
    const float* q_scale_ptr, const float* k_scale_ptr,
    const int B, const int num_heads, const int num_kv_heads,
    const int contig_k_row_stride, const int total_q, const int max_k_tiles, int physical_pages) {
    constexpr int TilesM = kDecodeFp8TilesM;
    constexpr int WaveBytes = 2 * kSlotBytes;
    static_assert(TilesM == 2 && WaveBytes == 4096);
    __shared__ __align__(16) int8_t smem[kWarps * WaveBytes];

    int gid = static_cast<int>(blockIdx.x);
    if constexpr (Verify) {
        // Interleave requests with equal work to spread page reads over memory channels.
        const int batch = gid % B;
        gid = work_prefix[batch] + gid / B;
    }
    const int hkv = static_cast<int>(blockIdx.z);
    if (hkv >= num_kv_heads || gid >= work_prefix[B]) return;
    const int b = find_batch(work_prefix, B, gid);
    const int* r = meta + b * kMetaStride;
    const int q_off = r[kMetaQOff];
    const int q_len = r[kMetaQLen];
    const int k_off = r[kMetaKOff];
    const int kv_len = r[kMetaKvLen];
    const int page_off = r[kMetaPageOff];
    const int n_q_tiles = r[kMetaNQTiles];
    const int qo_off = r[kMetaQoOff];
    const int local = gid - work_prefix[b];
    const int page_group = local / n_q_tiles;
    const int q_tile = local % n_q_tiles;
    const int warp_idx = __builtin_amdgcn_readfirstlane(threadIdx.x / kWarpSize);
    const int lane = threadIdx.x % kWarpSize;
    const int qph = num_heads / num_kv_heads;  // 4 head
    const int tokens_per_cta = kFp8DecodeBlockM / qph;  // 8 token
    const int q_row0 = q_tile * tokens_per_cta;
    if (q_row0 >= q_len) return;
    const int remaining_q = q_len - q_row0;
    const int tile_q_count = remaining_q < tokens_per_cta ? remaining_q : tokens_per_cta;

    uint32_t bounds[TilesM];
    uint32_t max_boundary = 0;
    uint32_t min_boundary = kv_len;
    #pragma unroll
    for (int m = 0; m < TilesM; ++m) {
        const int row = m * kMmaM + lane % kMmaM;
        const int token = row / qph;
        uint32_t boundary = 0;
        if (token < tile_q_count) {
            const int q_local = q_row0 + token;
            if (KE != nullptr) {
                boundary = KE[q_off + q_local];
                if constexpr (Verify) boundary = max(0, static_cast<int>(boundary));
            } else {
                const int end = q_local + qo_off + 1;
                boundary = static_cast<uint32_t>(end < kv_len ? (end > 0 ? end : 0) : kv_len);
            }
        }
        bounds[m] = boundary < static_cast<uint32_t>(kv_len) ? boundary : kv_len;
        max_boundary = max_boundary > bounds[m] ? max_boundary : bounds[m];
        if constexpr (Verify) min_boundary = min(min_boundary, bounds[m]);
    }
    // k_end need not be monotonic: use all rows, not just the last Q row.
    #pragma unroll
    for (int delta = 8; delta > 0; delta >>= 1) {
        const uint32_t other = __shfl_xor(max_boundary, delta, kWarpSize);
        max_boundary = max_boundary > other ? max_boundary : other;
        if constexpr (Verify) min_boundary = min(min_boundary, __shfl_xor(min_boundary, delta, kWarpSize));
    }
    const int max_ke = static_cast<int>(max_boundary);
    const int visible_pages = (max_ke + kPageSize - 1) / kPageSize;
    const int pages_per_group = r[kMetaPagesPerGroup];
    const int page_begin = page_group * pages_per_group;
    const int page_limit = page_begin + pages_per_group;
    const int page_end = page_limit < visible_pages ? page_limit : visible_pages;
    if (page_begin >= page_end) return;

    const int wave_off = __builtin_amdgcn_readfirstlane(warp_idx * WaveBytes);
    const int lds_addr = static_cast<int>(reinterpret_cast<size_t>(smem)) + wave_off;
    const int64_t q_stride = static_cast<int64_t>(num_heads) * kHeadDim;
    union_vec16_fp8 q_reg[TilesM][2];
    #pragma unroll
    for (int m = 0; m < TilesM; ++m) {
        const int row_start = m * kMmaM;
        const int left = tile_q_count * qph - row_start;
        // MLS on gfx938 cannot load zero rows. Invalid tiles load one safe row,
        // then bounds=0 suppresses all of their scores.
        const int valid = left < 1 ? 1 : (left > kMmaM ? kMmaM : left);
        const int row = left > 0 ? row_start : 0;
        const uint8_t* q_ptr = A_data +
            static_cast<int64_t>(q_off + q_row0 + row / qph) * q_stride +
            (hkv * qph + row % qph) * kHeadDim;
        vec4_uint srsrc;
        srsrc[2] = kHeadDim;
        srsrc[3] = static_cast<uint32_t>(kMmaM - valid) << 8;
        *(uint64_t*)&srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(q_ptr));
        inline_matrix_load_128x16_b8_lds_trans<0, 1>(smem, srsrc, wave_off, 0);
        flash::wait_buffer_data_arrived<false>(0);
        DS_READ_MATRIX_64x16_B8(lds_addr,        q_reg[m][0].i32x4, true)
        DS_READ_MATRIX_64x16_B8(lds_addr + 1024, q_reg[m][1].i32x4, true)
        flash::wait_lds_data_arrived<false>(0);
    }

    const float scale = q_scale_ptr[0] * k_scale_ptr[0];
    for (int page = page_begin + warp_idx; page < page_end; page += kWarps) {
        const int page_base = page * kPageSize;
        const int page_valid = kv_len - page_base < kPageSize ? kv_len - page_base : kPageSize;
        const uint8_t* page_ptr;
        int row_stride;
        if (page_ids != nullptr) {
            int phys = page_ids[page_off + page];
            if constexpr (Verify) {
                if (static_cast<unsigned>(phys) >= static_cast<unsigned>(physical_pages)) {
                    __builtin_trap();
                    return;
                }
            }
            page_ptr = B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) *
                                   kPageSize * kHeadDim;
            row_stride = kHeadDim;
        } else {
            page_ptr = B_data + hkv * kHeadDim +
                static_cast<int64_t>(k_off + page_base) * contig_k_row_stride;
            row_stride = contig_k_row_stride;
        }
        float head_max[TilesM];
        #pragma unroll
        for (int m = 0; m < TilesM; ++m) head_max[m] = -std::numeric_limits<float>::infinity();
        auto load_chunk = [&](int chunk) {
            const int left = page_valid - chunk;
            const int valid = left < kGroupTokens ? left : kGroupTokens;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                vec4_uint srsrc;
                srsrc[2] = row_stride;
                srsrc[3] = (static_cast<uint32_t>(kGroupTokens - valid) << 8) + kKRearrangeBit;
                *(uint64_t*)&srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
                    page_ptr + static_cast<int64_t>(chunk) * row_stride + half * 64));
                const int offset = __builtin_amdgcn_readfirstlane(wave_off + half * kSlotBytes);
                inline_matrix_load_64x32_b8_lds_rearrange<0, 1>(smem, srsrc, offset, 0);
            }
        };
        const int visible = min(page_valid, max_ke - page_base);
        const bool full = Verify && page_base + kPageSize <= static_cast<int>(min_boundary);
        load_chunk(0);
        #pragma unroll 1
        for (int chunk = 0; chunk < visible; chunk += kGroupTokens) {
            flash::wait_buffer_data_arrived<false>(0);
            union_vec16_fp8 k_regs[2][2];  // [half][n]
            DS_READ_MATRIX_64x16_B8(lds_addr,                  k_regs[0][0].i32x4, true)
            DS_READ_MATRIX_64x16_B8(lds_addr + 1024,           k_regs[0][1].i32x4, true)
            DS_READ_MATRIX_64x16_B8(lds_addr + kSlotBytes,        k_regs[1][0].i32x4, true)
            DS_READ_MATRIX_64x16_B8(lds_addr + kSlotBytes + 1024, k_regs[1][1].i32x4, true)
            flash::wait_lds_data_arrived<false>(0);
            // All four DS reads have retired, so the next MLS can reuse
            // the wave's private LDS while MMAC consumes the current VGPRs.
            if (chunk + kGroupTokens < visible) load_chunk(chunk + kGroupTokens);
            if (full) {
                compute_decode_group<true>(q_reg, k_regs, head_max, bounds, page_base + chunk, kv_len, lane);
            } else {
                compute_decode_group<false>(q_reg, k_regs, head_max, bounds, page_base + chunk, kv_len, lane);
            }
        }
        #pragma unroll
        for (int m = 0; m < TilesM; ++m) {
            float mx = head_max[m];
            mx = fmaxf(mx, __shfl_xor(mx, 16, kWarpSize));
            mx = fmaxf(mx, __shfl_xor(mx, 32, kWarpSize));
            const int row = m * kMmaM + lane % kMmaM;
            const int token = row / qph;
            if (lane < kMmaM && token < tile_q_count) {
                const int hq = hkv * qph + row % qph;
                if (mx != -std::numeric_limits<float>::infinity()) mx *= scale;
                const int q = q_off + q_row0 + token;
                if constexpr (Verify) {
                    const auto quartet = static_cast<int64_t>(hq) * (total_q / 4) + q / 4;
                    D_data[(quartet * max_k_tiles + page) * 4 + q % 4] = mx;
                } else {
                    D_data[(static_cast<int64_t>(hq) * max_k_tiles + page) * total_q + q] = mx;
                }
            }
        }
    }
}

#else  // !__gfx938__: stub so the fatbinary links; the host never launches fp8 elsewhere.

template<bool Verify>
__global__ void __launch_bounds__(kNumThreads, 2)
msa128_stage1_page_max_decode_fp8(
    const uint8_t*, const uint8_t*, float*, const uint32_t*, const int*, const int*,
    const int*, const float*, const float*, const int, const int, const int, const int,
    const int, const int, int) {}

#endif  // __gfx938__

}  // namespace

void launch_msa128_stage1_decode_fp8_gfx938(
    const uint8_t* q_ptr,
    const uint8_t* k_ptr,
    float* d_ptr,
    const uint32_t* ke_ptr,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    const float* q_scale,
    const float* k_scale,
    int B,
    int total_work,
    int Hq,
    int Hkv,
    int contig_k_row_stride,
    int total_q,
    int max_k_tiles,
    hipStream_t stream) {
    if (total_work <= 0 || total_q <= 0) return;
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    msa128_stage1_page_max_decode_fp8<false><<<grid, block, 0, stream>>>(
        q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, q_scale, k_scale, B, Hq,
        Hkv, contig_k_row_stride, total_q, max_k_tiles, 0);
}

void launch_verify8_stage1_decode_fp8_gfx938(
    const uint8_t* q_ptr,
    const uint8_t* k_ptr,
    float* d_ptr,
    const uint32_t* ke_ptr,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    const float* q_scale,
    const float* k_scale,
    int B,
    int total_work,
    int Hq,
    int Hkv,
    int contig_k_row_stride,
    int total_q,
    int max_k_tiles,
    hipStream_t stream, int physical_pages) {
    if (total_work <= 0 || total_q <= 0) return;
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    msa128_stage1_page_max_decode_fp8<true><<<grid, block, 0, stream>>>(
        q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, q_scale, k_scale, B, Hq,
        Hkv, contig_k_row_stride, total_q, max_k_tiles, physical_pages);
}
