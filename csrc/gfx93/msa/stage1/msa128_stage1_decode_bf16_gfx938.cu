// MSA Stage1 page-max, bf16 DECODE, gfx938 (MLS). v1/v2/v3 = MSA_STAGE1_KERNEL v7/v8/v9.
#include <cstdint>

#include <hip/hip_runtime.h>

#include "msa128_stage1_common.cuh"
#include "msa128_stage1_launch.h"
#include "gfx93/msa/common/msa_utils.h"

namespace {



#if defined(__gfx938__)

/*
 * decode_v1：4 个 wave 合作处理同一个 page，按页顺序推进。
  * 环境变量：MSA_STAGE1_KERNEL=v7
 *
 * 环境变量：MSA_STAGE1_KERNEL=v7
 * 当前实例：<tBlockM=16, tChunk=32, tPages=8>
 *
 * Q 分块：
 *   tBlockM 表示 Q token × Q heads/KV head 展开后的 M 行数。 Hq/Hkv=4 时，一个 block 的 Q tile 覆盖 16/4=4 个 Q。
 *   4 个 wave 都持有相同的 Q tile，计算不同的 KV token 区间。 每请求 R=8 时，需要两个 Q tile，分别处理 Q0~3 和 Q4~7。
 *
 * Page / wave 分工：一个 block 顺序处理 8 个 page。对每个 page，4 个 wave 各处理一个 32-token chunk：
 *
 * K 加载： Global -> MLS 32x32 -> LDS -> DS_READ_MATRIX_32X32 -> VGPR。没有预取流水。
 *
 * LDS：
 *   每 wave：32 × 128 × sizeof(BF16) = 8KB。每 block：4 × 8KB = 32KB。
 *   跨 wave 归约暂存区 max_scratch 复用 k_smem，不额外增加 LDS。
 *
 * 归约与同步：
 *   每个 wave 先计算本 chunk 的局部最大值。wave 内 shuffle 归约后，将结果写入 LDS。
 *   再合并 4 个 wave 的结果，得到整个 page 的最大值。当前每页有 3 次 __syncthreads()。
 *
 * 缺点：但需要跨 wave 同步和归约。
 */
template <int tBlockM, int tChunk, int tPages>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_decode_v1(  // v7版本，lds 32KB
    scalar_t* A_data,
    scalar_t* B_data,
    float* D_data,
    const uint32_t* KE,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    const int B,
    const int num_heads,
    const int num_kv_heads,
    const int contig_k_row_stride,
    const int total_q,
    const int max_k_tiles) {
    // constexpr int kRowsPerWarp = tBlockM / kWarps;
    constexpr int kRowsPerWarp = tBlockM;
    constexpr int kTilesM = kRowsPerWarp / kMmaM;
    constexpr int kTilesN = tChunk / kMmaN;
    constexpr int kChunks = kPageSize / tChunk;
    static_assert(kChunks == kWarps, "chunk-per-warp split needs kChunks == kWarps");
    // static_assert(tChunk == kV5Chunk, "v5 chunk must be 32 for MLS 32x32");
    // static_assert(kChunks == 4, "v5 expects 4 chunks per page");

    // __shared__ __align__(16) scalar_t k_smem[kV5NumPanels * kV5PanelElems];
    __shared__ __align__(16) scalar_t k_smem[kWarps * kV5NumPanels * kV5PanelElems];
    // __shared__ float max_scratch[kWarps][kMmaM];
    float* max_scratch = reinterpret_cast<float*>(k_smem);

    const int gid = static_cast<int>(blockIdx.x);
    const int hkv = static_cast<int>(blockIdx.z);
    if (hkv >= num_kv_heads) {
        return;
    }
    const int total_work = work_prefix[B];
    if (gid >= total_work) {
        return;
    }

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
    const int page_group = n_q_tiles > 0 ? local / n_q_tiles : 0;
    const int q_tile = n_q_tiles > 0 ? local % n_q_tiles : 0;

    const int tid = threadIdx.x;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tid / kWarpSize);
    const int lane = tid % kWarpSize;
    const int qhead_per_kv = num_heads / num_kv_heads;
    const int tokens_per_cta = qhead_per_kv > 0 ? tBlockM / qhead_per_kv : tBlockM;
    const int q_row0 = q_tile * tokens_per_cta;
    if (q_row0 >= q_len) {
        return;
    }

    uint32_t bnd_reg;
    {
        const int row = lane % kMmaM;
        const int token_local = qhead_per_kv > 0 ? row / qhead_per_kv : row;
        const int q_local = q_row0 + token_local;
        uint32_t ke = 0;
        if (q_local < q_len) {
            if (KE != nullptr) {
                ke = KE[q_off + q_local];
            } else {
                const int end = q_local + qo_off + 1;
                ke = static_cast<uint32_t>(end < kv_len ? (end > 0 ? end : 0) : kv_len);
            }
        }
        bnd_reg = ke;
    }

    const int n_pages = (kv_len + kPageSize - 1) / kPageSize;
    int page_begin = page_group * tPages;
    int page_end = page_begin + tPages;
    if (page_end > n_pages) {
        page_end = n_pages;
    }
    if (page_begin >= n_pages) {
        return;
    }
    {
        const int last_row = tBlockM - 1;
        const int token_local = qhead_per_kv > 0 ? last_row / qhead_per_kv : last_row;
        const int q_local = q_row0 + token_local;
        const int last_q = q_local < q_len ? q_local : q_len - 1;
        int max_ke = 0;
        if (last_q >= 0) {
            max_ke = static_cast<int>(
                KE != nullptr ? KE[q_off + last_q]
                              : static_cast<uint32_t>(
                                    last_q + qo_off + 1 < kv_len
                                        ? (last_q + qo_off + 1 > 0 ? last_q + qo_off + 1 : 0)
                                        : kv_len));
        }
        if (page_begin * kPageSize >= max_ke) {
            return;
        }
    }

    const bool is_paged = page_ids != nullptr;
    const int q_stride = kHeadDim * num_heads;
    const int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_smem));

    // ---- A: Q=1 debug fills ones; otherwise HBM -> registers (same as v4).
    half4_t A_reg[8];
    {
        if constexpr (kV5ForceQOnes) {
            half4_t ones;
            *reinterpret_cast<uint64_t*>(&ones) = 0x3F803F803F803F80ull;  // bf16 1.0 x4
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                A_reg[k] = ones;
            }
        } else {
            const int dim_chunk = (lane / kMmaM) * 4;
            const int row = lane % kMmaM;
            const int token_local = qhead_per_kv > 0 ? row / qhead_per_kv : row;
            const int head_local = qhead_per_kv > 0 ? row % qhead_per_kv : 0;
            const int q_row = q_row0 + token_local;     
            const bool row_ok = q_row < q_len;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                *reinterpret_cast<uint64_t*>(&A_reg[k]) = 0;
                if (row_ok) {
                    const int q_bytes = ((q_off + q_row) * q_stride + (hkv * qhead_per_kv + head_local) * 
                    kHeadDim + dim_chunk + k * kMmaK) * 2;
                    cp_async2_vgpr(reinterpret_cast<intx2*>(&A_reg[k]), A_data, q_bytes, true);
                }
            }
            asm volatile("s_waitcnt vmcnt(0)");
        }
    }

    for (int page_local = page_begin; page_local < page_end; ++page_local) {
        const int page_base = page_local * kPageSize;
        const int page_valid = kv_len - page_base < kPageSize ? (kv_len - page_base) : kPageSize;
        if (page_valid <= 0) {
            break;
        }

        scalar_t* B_head0;
        int b_row_stride;
        int b_row_off;
        if (is_paged) {
            const int phys = page_ids[page_off + page_local];
            B_head0 = B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) *
                                  kPageSize * kHeadDim;
            b_row_stride = kHeadDim;
            b_row_off = 0;
        } else {
            B_head0 = B_data + hkv * kHeadDim;
            b_row_stride = contig_k_row_stride;
            b_row_off = k_off + page_base;
        }

        float head_max;
        head_max = -std::numeric_limits<float>::infinity();

        // Column-split MLS: 4 warps share the same token rows; nm_filter is
        // identical across warps (no gfx938 all-OOB warp WA needed).
        const int c = warp_idx;
        const int chunk_start = c * kV5Chunk;
        const int valid_rows = page_valid - chunk_start;
        if (valid_rows > 0) {
            for(int p = 0; p < kV5NumPanels; p++) {
                vec4_uint k_srsrc;
                k_srsrc[2] = b_row_stride;
                const int nm_filter = inline_min_max<0, 32>(kV5Chunk - valid_rows);
                k_srsrc[3] = nm_filter << 8;
                k_srsrc[3] |= (0b1 << 16);
                *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
                B_head0 + static_cast<int64_t>(b_row_off + chunk_start) * b_row_stride +
                p * kV5PanelSize));
                int lds_off = warp_idx * (128 * 32 * 2) + p * kV5PanelBytes;
                inline_matrix_load_32x32_b16_lds_trans<0, 1>(k_smem, k_srsrc, lds_off, 0);
            }
            flash::wait_buffer_data_arrived<false>(0);

            union_vec4_f16x2<bhalf_t> k_reg[8];
            #pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                const int panel_off = k_lds_base + warp_idx * (128 * 32 * 2) + p * kV5PanelBytes;
                DS_READ_MATRIX_32X32_B16(
                    panel_off, k_reg[p * 2].f16, k_reg[p * 2 + 1].f16, true);
            }
            flash::wait_lds_data_arrived<false>(0);

            floatx4 C_reg[kTilesN];
            #pragma unroll
            for (int n = 0; n < kTilesN; ++n) {
                C_reg[n] = {0.0f, 0.0f, 0.0f, 0.0f};
            }

            #pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        builtin_amdgcn_mmac_bf16(
                            A_reg[p * 2 + k],
                            *reinterpret_cast<const half4_t*>(&k_reg[p * 2 + n].f16x4[k]),
                            C_reg[n]);
                    }
                }
            }

            // Fast path when the whole 32-col chunk is inside [0, min(bnd,kv_len)).
            const int col0 = page_base + chunk_start;
            const int col1 = col0 + kV5Chunk;

            const uint32_t bnd = bnd_reg;
            const uint32_t lim =
                bnd < static_cast<uint32_t>(kv_len) ? bnd : static_cast<uint32_t>(kv_len);
            if (col1 <= static_cast<int>(lim)) {
                #pragma unroll
                for (int n = 0; n < kTilesN; ++n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        head_max = fmaxf(head_max, C_reg[n][j]);
                    }
                }
            } else if (col0 < static_cast<int>(lim)) {
                const int col_base0 = col0 + (lane / kMmaN);
                #pragma unroll
                for (int n = 0; n < kTilesN; ++n) {
                    const int col_base = col_base0 + n * kMmaN;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + j * 4;
                        if (static_cast<uint32_t>(col) < lim) {
                            head_max = fmaxf(head_max, C_reg[n][j]);
                        }
                    }
                }
            }
        }
        __syncthreads();

        float mx = head_max;
        mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
        mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
        if ((lane / kMmaM) == 0) {
            max_scratch[warp_idx * kMmaM + lane] = mx;
        }
        __syncthreads();

        if ((lane / kMmaM) == 0) {
            const float page_max = fmaxf(fmaxf(max_scratch[0 * kMmaM + lane], max_scratch[1 * kMmaM + lane]),
                                        fmaxf(max_scratch[2 * kMmaM + lane], max_scratch[3 * kMmaM + lane]));
            const int row = lane;
            const int token_local = qhead_per_kv > 0 ? row / qhead_per_kv : row;
            const int head_local = qhead_per_kv > 0 ? row % qhead_per_kv : 0;
            const int q_row = q_row0 + token_local;
            if (q_row < q_len) {
                const int hq = hkv * qhead_per_kv + head_local;
                D_data[(static_cast<int64_t>(hq) * max_k_tiles + page_local) * total_q +
                    q_off + q_row] = page_max;
            }
        }
        __syncthreads();
    }
}

#else  // !__gfx938__ — stub so fatbinary still links; host never launches v5 here.

template <int tBlockM, int tChunk, int tPages>
__global__ void __launch_bounds__(kNumThreads, 6)
msa128_stage1_page_max_decode_v1(
    scalar_t* /*A_data*/,
    scalar_t* /*B_data*/,
    float* /*D_data*/,
    const uint32_t* /*KE*/,
    const int* /*page_ids*/,
    const int* /*meta*/,
    const int* /*work_prefix*/,
    const int /*B*/,
    const int /*num_heads*/,
    const int /*num_kv_heads*/,
    const int /*contig_k_row_stride*/,
    const int /*total_q*/,
    const int /*max_k_tiles*/) {}

#endif  // __gfx938__

void launch_msa128_stage1_decode_v1(
    scalar_t* q_ptr,
    scalar_t* k_ptr,
    float* d_ptr,
    const uint32_t* ke_ptr,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    int B,
    int total_work,
    int Hq,
    int Hkv,
    int contig_k_row_stride,
    int total_q,
    int max_k_tiles,
    hipStream_t stream) {
    if (total_work <= 0 || total_q <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    msa128_stage1_page_max_decode_v1<kDecodeBlockM, kV5Chunk, kPrefillPages><<<grid, block, 0, stream>>>(
        q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
        contig_k_row_stride, total_q, max_k_tiles);
}

#if defined(__gfx938__)

/*
 * decode_v2：每个 wave 独立处理完整 page，不同 wave 并行处理不同页。
 *
 * 环境变量：MSA_STAGE1_KERNEL=v8
 * 当前实例：<tBlockM=32, tChunk=32, tPages=12>
 *
 * Q 分块：
 *   Hq/Hkv=4 时，一个 block 的 Q tile 覆盖 32/4=8 个 Q。
 *   每个 wave 都持有相同的 32 行 Q，共两个 16 行 M tile：
 *     M tile0：Q0~3 的 4 个 head
 *     M tile1：Q4~7 的 4 个 head
 *   同一个 K chunk 加载后，供两个 M tile 复用。
 *
 * Page / wave 分工：
 *   一个 block 处理 12 个 page，按 wave 编号交错分配：
 *
 *   每个 wave 顺序处理自己的 page。
 *   每页包含 4 个 32-token chunk，依次计算并累积 page max。
 *
 * K 加载：
 *   Global -> MLS 64x16 -> LDS -> DS_READ_MATRIX_32X16 -> VGPR。没有显式预取流水。
 *
 * LDS：
 *   每 wave：32 × 128 × sizeof(BF16) = 8KB。每 block：4 × 8KB = 32KB。每个 wave 使用独立 LDS 区域。
 *
 * 归约与同步：
 *   一个 page 的全部计算和最大值归约都由同一个 wave 完成。
 *   只需 wave 内 shuffle，不需要跨 wave 归约或 block barrier。
 *
 * 特点：
 *   相比 v1，采用页间并行，取消每页的跨 wave 同步与归约。
 *   当前 M tile 扩大到32行，在4:1场景下可一次覆盖每请求8个 Q，
 *   避免将 R=8 拆成两个 Q tile 后重复加载同一请求的 K。
 */
template <int tBlockM, int tChunk, int tPages>
__global__ void __launch_bounds__(kNumThreads, 2)
msa128_stage1_page_max_decode_v2(
    scalar_t* A_data,
    scalar_t* B_data,
    float* D_data,
    const uint32_t* KE,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    const int B,
    const int num_heads,
    const int num_kv_heads,
    const int contig_k_row_stride,
    const int total_q,
    const int max_k_tiles) {
    static_assert(tBlockM == 2 * kMmaM, "decode_v4 needs one 16-row Q tile per wave");
    static_assert(tChunk == kV5Chunk, "decode_v4 needs 32-token MLS chunks");
    // static_assert(tPages == 8 && kWarps == 4, "decode_v4 needs two pages per wave");
    static_assert(kNumThreads == kWarps * kWarpSize, "decode_v4 needs four waves");
    constexpr int kTilesN = tChunk / kMmaN;
    constexpr int kTilesM = tBlockM / kMmaM;
    constexpr int kChunks = kPageSize / tChunk;
    constexpr int kWaveKElems = kV5NumPanels * kV5PanelElems;
    constexpr int kWaveKBytes = kWaveKElems * sizeof(scalar_t);
    static_assert(kWarps * kWaveKBytes == 32 * 1024, "decode_v4 LDS must be 32KB");
    __shared__ __align__(16) scalar_t k_smem[kWarps * kWaveKElems];

    const int gid = static_cast<int>(blockIdx.x);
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
    const int page_group = local / n_q_tiles;  // n方向
    const int q_tile = local % n_q_tiles;  // m方向

    const int warp_idx = __builtin_amdgcn_readfirstlane(threadIdx.x / kWarpSize);
    const int lane = threadIdx.x % kWarpSize;
    const int qhead_per_kv = num_heads / num_kv_heads;
    const int tokens_per_cta = tBlockM / qhead_per_kv;
    const int q_row0 = q_tile * tokens_per_cta;
    
    const int m_valid = min(kTilesM, ((q_len - q_row0) * qhead_per_kv + kMmaM - 1) / kMmaM);
    if (q_row0 >= q_len) return;

    const int tile_q_count = min(tokens_per_cta, q_len - q_row0);
    const int last_q = q_row0 + tile_q_count - 1;
    uint32_t last_boundary;
    if (KE != nullptr) {
        last_boundary = KE[q_off + last_q];
    } else {
        const int end = last_q + qo_off + 1;
        last_boundary = static_cast<uint32_t>(end < kv_len ? (end > 0 ? end : 0) : kv_len);
    }
    const int max_ke = last_boundary < static_cast<uint32_t>(kv_len) ? static_cast<int>(last_boundary) : kv_len;

    const int visible_pages = (max_ke + kPageSize - 1) / kPageSize;

    const int page_begin = page_group * tPages;

    if (page_begin >= visible_pages) return;

    const int page_end = min(page_begin + tPages, visible_pages);

    half4_t A_reg[kTilesM][8];
    uint32_t lim[kTilesM];
    for(int m = 0; m < kTilesM; m++) {
        const int row = m * kMmaM + lane % kMmaM;
        const int q_local = q_row0 + row / qhead_per_kv;
        const int hq = hkv * qhead_per_kv + row % qhead_per_kv;
        const bool row_ok = q_local < q_len;
        uint32_t boundary = 0;
        if (row_ok) {
            if (KE != nullptr) {
                boundary = KE[q_off + q_local];
            } else {
                const int end = q_local + qo_off + 1;
                boundary = static_cast<uint32_t>(end < kv_len ? (end > 0 ? end : 0) : kv_len);
            }
        }

        lim[m] = boundary < static_cast<uint32_t>(kv_len) ? boundary : static_cast<uint32_t>(kv_len);

        const int q_stride = num_heads * kHeadDim;
        const int dim_chunk = (lane / kMmaM) * 4;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            *reinterpret_cast<uint64_t*>(&A_reg[m][k]) = 0;
            if (row_ok) {
                const int q_bytes = ((q_off + q_local) * q_stride + hq * kHeadDim +
                                    dim_chunk + k * kMmaK) * sizeof(scalar_t);
                cp_async2_vgpr(reinterpret_cast<intx2*>(&A_reg[m][k]), A_data, q_bytes, true);
            }
        }
    }
    flash::wait_buffer_data_arrived<false>(0);

    const bool is_paged = page_ids != nullptr;
    const int wave_lds_off = warp_idx * kWaveKBytes;
    const int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_smem));

    // No block-wide barriers: waves may have different page/chunk counts at
    // the KV tail because they never consume another wave's LDS or results.
    for (int page_local = page_begin + warp_idx; page_local < page_end; page_local += kWarps) {
        const int page_base = page_local * kPageSize;
        const int page_valid = kv_len - page_base < kPageSize ? kv_len - page_base : kPageSize;
        scalar_t* B_head0;
        int b_row_stride;
        int b_row_off;
        if (is_paged) {
            const int phys = page_ids[page_off + page_local];
            B_head0 = B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) *
                                  kPageSize * kHeadDim;
            b_row_stride = kHeadDim;
            b_row_off = 0;
        } else {
            B_head0 = B_data + hkv * kHeadDim;
            b_row_stride = contig_k_row_stride;
            b_row_off = k_off + page_base;
        }

        float head_max[kTilesM];
        #pragma unroll
        for (int m = 0; m < kTilesM; ++m) head_max[m] = -std::numeric_limits<float>::infinity();
        #pragma unroll 1
        for (int c = 0; c < kChunks; ++c) {
            const int chunk_start = c * tChunk;
            if (page_base + chunk_start >= max_ke) break;
            const int valid_rows = page_valid - chunk_start;
            if (valid_rows <= 0) break;

            // Load the complete 32x128 chunk into this wave's private buffer.
            // All four MLS operations finish before DS_READ; no pipelining.

            // mls_32_32 + ds_32*16
            // #pragma unroll
            // for (int p = 0; p < kV5NumPanels; ++p) {
            //     vec4_uint k_srsrc;
            //     k_srsrc[2] = b_row_stride;
            //     k_srsrc[3] = inline_min_max<0, 32>(tChunk - valid_rows) << 8;
            //     *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
            //         B_head0 + static_cast<int64_t>(b_row_off + chunk_start) * b_row_stride +
            //         p * kV5PanelSize));
            //     int lds_off = wave_lds_off + p * kV5PanelBytes;
            //     inline_matrix_load_32x32_b16_lds_trans<0, 1>(k_smem, k_srsrc, lds_off, 0);
            // }
            // flash::wait_buffer_data_arrived<false>(0);

            // union_vec4_f16x2<bhalf_t> k_reg[8];
            // #pragma unroll
            // for (int p = 0; p < kV5NumPanels; ++p) {
            //     const int panel_off = k_lds_base + wave_lds_off + p * kV5PanelBytes;
            //     DS_READ_MATRIX_32X32_B16(
            //         panel_off, k_reg[p * 2].f16, k_reg[p * 2 + 1].f16, true);
            // }
            // flash::wait_lds_data_arrived<false>(0);

            // mls_64_16 + ds_32_16
            #pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                vec4_uint k_srsrc;
                k_srsrc[2] = b_row_stride;
                const int token_half = p >> 1;
                const int missing_rows = inline_min_max<0, 16>(16 - (valid_rows - token_half * 16));
                k_srsrc[3] = missing_rows << 8;
                *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
                    B_head0 + static_cast<int64_t>(b_row_off + chunk_start + (p>>1) * 16) 
                    * b_row_stride + (p&1) * 64));
                int lds_off = wave_lds_off + p * kV5PanelBytes;
                inline_matrix_load_64x16_b16_lds_trans<0, 1>(k_smem, k_srsrc, lds_off, 0);
            }
            flash::wait_buffer_data_arrived<false>(0);

            union_vec4_f16x2<bhalf_t> k_reg[8];
            #pragma unroll
            for (int nn = 0; nn < kTilesN; ++nn) {  // 32/16=2
                #pragma unroll
                for (int p = 0; p < kV5NumPanels; ++p) {
                    const int panel_off = k_lds_base + wave_lds_off + nn * 2 * kV5PanelBytes
                                                    + p * kV5PanelBytes / 2;
                    DS_READ_MATRIX_32X16_B16(panel_off, k_reg[p * 2 + nn].f16, true);
                }
            } 
            flash::wait_lds_data_arrived<false>(0);

            floatx4 C_reg[kTilesM][kTilesN];  // 2
            #pragma unroll
            for (int m = 0; m < kTilesM; ++m) 
                #pragma unroll
                for (int n = 0; n < kTilesN; ++n) 
                    C_reg[m][n] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int m = 0; m < kTilesM; ++m) {
                if(m >= m_valid) continue;
                #pragma unroll
                for (int p = 0; p < kV5NumPanels; ++p) {
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        #pragma unroll
                        for (int n = 0; n < kTilesN; ++n) {  // n:32/16=2
                            builtin_amdgcn_mmac_bf16(
                                A_reg[m][p * 2 + k],
                                *reinterpret_cast<const half4_t*>(&k_reg[p * 2 + n].f16x4[k]),
                                C_reg[m][n]);
                        }
                    }
                }

                const int col0 = page_base + chunk_start;
                if (col0 + tChunk <= static_cast<int>(lim[m])) {
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) head_max[m] = fmaxf(head_max[m], C_reg[m][n][j]);
                    }
                } else if (col0 < static_cast<int>(lim[m])) {
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = col0 + lane / kMmaN + n * kMmaN + j * 4;
                            if (static_cast<uint32_t>(col) < lim[m])
                                head_max[m] = fmaxf(head_max[m], C_reg[m][n][j]);    
                        }
                    }
                }
            }
        }

        // Each Q row spans lanes row + {0,16,32,48}. Its owner writes once.
        #pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            if(m >= m_valid) continue;
            const int row = m * kMmaM + lane % kMmaM;
            const int q_local = q_row0 + row / qhead_per_kv;
            const int hq = hkv * qhead_per_kv + row % qhead_per_kv;
            float mx = fmaxf(head_max[m], __shfl_xor(head_max[m], 16, kWarpSize));
            mx = fmaxf(mx, __shfl_xor(mx, 32, kWarpSize));
            if (lane < kMmaM && q_local < q_len)
                D_data[(static_cast<int64_t>(hq) * max_k_tiles + page_local) * total_q + q_off + q_local] = mx;
        }
    }
}

#else

template <int tBlockM, int tChunk, int tPages>
__global__ void __launch_bounds__(kNumThreads, 2)
msa128_stage1_page_max_decode_v2(
    scalar_t*, scalar_t*, float*, const uint32_t*, const int*, const int*,
    const int*, const int, const int, const int, const int, const int, const int) {}

#endif  // __gfx938__

void launch_msa128_stage1_decode_v2(
    scalar_t* q_ptr, scalar_t* k_ptr, float* d_ptr,
    const uint32_t* ke_ptr, const int* page_ids, const int* meta,
    const int* work_prefix, int B, int total_work, int Hq, int Hkv,
    int contig_k_row_stride, int total_q, int max_k_tiles, hipStream_t stream) {
    if (total_work <= 0 || total_q <= 0) return;
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    msa128_stage1_page_max_decode_v2<kDecodeV2BlockM, kV5Chunk, kDecodeV2Pages>
        <<<grid, block, 0, stream>>>(
            q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
            contig_k_row_stride, total_q, max_k_tiles);
}

// decode_v5 keeps decode_v4's page schedule and MMA/reduction, but each wave
// loads its K operand directly into VGPRs instead of staging it through LDS.
// This baseline waits for all K loads before MMA; it does not prefetch.

#if defined(__gfx938__)

/*
 * decode_v3：每个 wave 独立处理完整 page，K 直接从 Global 加载到 VGPR。
 *
 * 环境变量：MSA_STAGE1_KERNEL=v9
 * 当前实例：<tBlockM=16, tChunk=32, tPages=12>
 *
 * Page / wave 分工： 与 decode_v2 相同
 *
 *   每个 wave 对一个 page 顺序处理4个32-token chunk，
 *   在寄存器中累积该页的最大值。
 *
 * K 加载：
 *   Global -> cp_async2_vgpr / buffer_load -> VGPR。
 *   按 MMAC 所需的寄存器布局直接加载 K。
 *   当前没有预取下一 chunk。
 *
 * 特点：
 *   省去 K 的 LDS 写入/读取过程，但增加直接 Global 加载指令。
 */
template <int tBlockM, int tChunk, int tPages>
__global__ void __launch_bounds__(kNumThreads, 2)
msa128_stage1_page_max_decode_v3(
    scalar_t* A_data,
    scalar_t* B_data,
    float* D_data,
    const uint32_t* KE,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    const int B,
    const int num_heads,
    const int num_kv_heads,
    const int contig_k_row_stride,
    const int total_q,
    const int max_k_tiles) {
    static_assert(tBlockM == kMmaM, "decode_v5 needs one 16-row Q tile per wave");
    static_assert(tChunk == kV5Chunk, "decode_v5 needs 32-token chunks");
    static_assert(kNumThreads == kWarps * kWarpSize, "decode_v5 needs four waves");
    constexpr int kTilesN = tChunk / kMmaN;
    constexpr int kChunks = kPageSize / tChunk;

    const int gid = static_cast<int>(blockIdx.x);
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
    const int qhead_per_kv = num_heads / num_kv_heads;
    const int tokens_per_cta = tBlockM / qhead_per_kv;
    const int q_row0 = q_tile * tokens_per_cta;
    const int row = lane % kMmaM;
    const int q_local = q_row0 + row / qhead_per_kv;
    const int hq = hkv * qhead_per_kv + row % qhead_per_kv;
    const bool row_ok = q_local < q_len;
    if (q_row0 >= q_len) return;

    uint32_t boundary = 0;
    if (row_ok) {
        if (KE != nullptr) {
            boundary = KE[q_off + q_local];
        } else {
            const int end = q_local + qo_off + 1;
            boundary = static_cast<uint32_t>(end < kv_len ? (end > 0 ? end : 0) : kv_len);
        }
    }
    __shared__ __align__(16) scalar_t k_smem[16384];
    const uint32_t lim = boundary < static_cast<uint32_t>(kv_len)
                             ? boundary : static_cast<uint32_t>(kv_len);

    half4_t A_reg[8];
    const int q_stride = num_heads * kHeadDim;
    const int dim_chunk = (lane / kMmaM) * 4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        *reinterpret_cast<uint64_t*>(&A_reg[k]) = 0;
        if (row_ok) {
            const int q_bytes = ((q_off + q_local) * q_stride + hq * kHeadDim +
                                 dim_chunk + k * kMmaK) * sizeof(scalar_t);
            cp_async2_vgpr(reinterpret_cast<intx2*>(&A_reg[k]), A_data, q_bytes, true);
        }
    }
    flash::wait_buffer_data_arrived<false>(0);

    const int n_pages = (kv_len + kPageSize - 1) / kPageSize;
    const int page_begin = page_group * tPages;
    const int page_end = page_begin + tPages < n_pages ? page_begin + tPages : n_pages;
    const bool is_paged = page_ids != nullptr;

    // Every wave owns its pages and registers, so no CTA barrier is needed.
    for (int page_local = page_begin + warp_idx; page_local < page_end; page_local += kWarps) {
        const int page_base = page_local * kPageSize;
        const int page_valid = kv_len - page_base < kPageSize ? kv_len - page_base : kPageSize;
        scalar_t* B_head0;
        int b_row_stride;
        int b_row_off;
        if (is_paged) {
            const int phys = page_ids[page_off + page_local];
            B_head0 = B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) *
                                  kPageSize * kHeadDim;
            b_row_stride = kHeadDim;
            b_row_off = 0;
        } else {
            B_head0 = B_data + hkv * kHeadDim;
            b_row_stride = contig_k_row_stride;
            b_row_off = k_off + page_base;
        }

        float head_max = -std::numeric_limits<float>::infinity();
        #pragma unroll 1
        for (int c = 0; c < kChunks; ++c) {
            const int chunk_start = c * tChunk;
            const int valid_rows = page_valid - chunk_start;
            if (valid_rows <= 0) break;

            // MMA B layout: n selects a 16-token tile, lane%16 selects its
            // token, and lane/16 selects four adjacent BF16 values in K.
            // Four 32-dim panels * two 16-dim steps cover the full 128 dims.
            half4_t K_reg[kV5NumPanels][2][kTilesN];
            scalar_t* k_chunk_base = B_head0 +
                static_cast<int64_t>(b_row_off + chunk_start) * b_row_stride;
            #pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        const int k_row = n * kMmaN + lane % kMmaN;
                        *reinterpret_cast<uint64_t*>(&K_reg[p][k][n]) = 0;
                        if (k_row < valid_rows) {
                            const int k_col = p * kV5PanelSize + k * kMmaK +
                                              (lane / kMmaN) * 4;
                            const int k_bytes = (k_row * b_row_stride + k_col) *
                                                sizeof(scalar_t);
                            cp_async2_vgpr(
                                reinterpret_cast<intx2*>(&K_reg[p][k][n]),
                                k_chunk_base, k_bytes, true);
                        }
                    }
                }
            }
            flash::wait_buffer_data_arrived<false>(0);

            floatx4 C_reg[kTilesN];
            #pragma unroll
            for (int n = 0; n < kTilesN; ++n) C_reg[n] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        builtin_amdgcn_mmac_bf16(
                            A_reg[p * 2 + k], K_reg[p][k][n], C_reg[n]);
                    }
                }
            }

            const int col0 = page_base + chunk_start;
            if (col0 + tChunk <= static_cast<int>(lim)) {
                #pragma unroll
                for (int n = 0; n < kTilesN; ++n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) head_max = fmaxf(head_max, C_reg[n][j]);
                }
            } else if (col0 < static_cast<int>(lim)) {
                #pragma unroll
                for (int n = 0; n < kTilesN; ++n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col0 + lane / kMmaN + n * kMmaN + j * 4;
                        if (static_cast<uint32_t>(col) < lim)
                            head_max = fmaxf(head_max, C_reg[n][j]);
                    }
                }
            }
        }

        float mx = fmaxf(head_max, __shfl_xor(head_max, 16, kWarpSize));
        mx = fmaxf(mx, __shfl_xor(mx, 32, kWarpSize));
        if (lane < kMmaM && row_ok) {
            D_data[(static_cast<int64_t>(hq) * max_k_tiles + page_local) * total_q +
                   q_off + q_local] = mx;
        }
    }
}

#else

template <int tBlockM, int tChunk, int tPages>
__global__ void __launch_bounds__(kNumThreads, 2)
msa128_stage1_page_max_decode_v3(
    scalar_t*, scalar_t*, float*, const uint32_t*, const int*, const int*,
    const int*, const int, const int, const int, const int, const int, const int) {}

#endif  // __gfx938__

void launch_msa128_stage1_decode_v3(
    scalar_t* q_ptr, scalar_t* k_ptr, float* d_ptr,
    const uint32_t* ke_ptr, const int* page_ids, const int* meta,
    const int* work_prefix, int B, int total_work, int Hq, int Hkv,
    int contig_k_row_stride, int total_q, int max_k_tiles, hipStream_t stream) {
    if (total_work <= 0 || total_q <= 0) return;
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    msa128_stage1_page_max_decode_v3<kDecodeBlockM, kV5Chunk, kDecodeV3Pages>
        <<<grid, block, 0, stream>>>(
            q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
            contig_k_row_stride, total_q, max_k_tiles);
}


}  // namespace

void launch_msa128_stage1_decode_bf16_gfx938(
    int kernel, const uint16_t* q_ptr, const uint16_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr,
    const int* page_ids, const int* meta, const int* work_prefix, int B, int total_work, int Hq,
    int Hkv, int contig_k_row_stride, int total_q, int max_k_tiles, hipStream_t stream) {
    auto* q = const_cast<scalar_t*>(q_ptr);
    auto* k = const_cast<scalar_t*>(k_ptr);
    if (kernel == 7) {
        launch_msa128_stage1_decode_v1(q, k, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, total_work,
                                       Hq, Hkv, contig_k_row_stride, total_q, max_k_tiles, stream);
    } else if (kernel == 9) {
        launch_msa128_stage1_decode_v3(q, k, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, total_work,
                                       Hq, Hkv, contig_k_row_stride, total_q, max_k_tiles, stream);
    } else {
        launch_msa128_stage1_decode_v2(q, k, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, total_work,
                                       Hq, Hkv, contig_k_row_stride, total_q, max_k_tiles, stream);
    }
}
