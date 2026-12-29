// MSA Stage1 page-max, bf16 PREFILL, gfx938 (MLS). v10 (default): single LDS stage, lean hot
// loop, in-place single-buffer MLS pipeline; v6: two LDS stages ping-pong.
#include <cstdint>

#include <hip/hip_runtime.h>

#include "msa128_stage1_fixed.cuh"
#include "msa128_stage1_launch.h"

namespace {

// (v5 -- one MLS 32x32 panel per warp per 32-token chunk, single LDS stage, per-lane
//  boundary branches -- was removed after v10 replaced it as the default: v10 is 4.5-19%
//  faster on every measured shape, 2026-11-04. v10 keeps v5's tile and K layout.)

// =============================================================================
// v10: v5 tile (BM=256, WM=64, 32-token chunk, one 8 KB stage, occupancy unchanged) with
// the fp8 v4 hot-loop changes plus an in-place single-buffer pipeline:
//
//   - bounds live in registers (no per-chunk boundary LDS reads); the min / max bound over
//     the warp's valid rows is computed once, so each chunk is classified with one scalar
//     compare: full -> straight v_max3 fold, fully masked -> no DS_READ / MMAC, edge ->
//     per-lane select. No exec-mask branches in the hot loop.
//   - once every warp has pulled chunk c into registers (lgkmcnt(0) + barrier), the stage
//     is free, so chunk c+1's MLS is issued before chunk c's MMAC / fold and its HBM latency
//     hides behind them. At the end of a page "c+1" is chunk 0 of the next page.
//   - 2 barriers per chunk. Fully visible pages use four unrolled chunks.
// =============================================================================

#if defined(__gfx938__)

template <int tBlockM, int tChunk, bool Fixed = false>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_v10(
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
    const int max_k_tiles, Msa128FixedPlan plan = {}) {
    constexpr int kRowsPerWarp = tBlockM / kWarps;
    constexpr int kTilesM = kRowsPerWarp / kMmaM;
    constexpr int kTilesN = tChunk / kMmaN;
    constexpr int kChunks = kPageSize / tChunk;
    static_assert(tChunk == kV5Chunk, "v10 chunk must be 32 for MLS 32x32");
    static_assert(kTilesN == 2, "v10 fold assumes two 16-column tiles per chunk");

    __shared__ __align__(16) scalar_t k_smem[kV5NumPanels * kV5PanelElems];

    const int hkv = Fixed ? 0 : int(blockIdx.z);
    if constexpr (!Fixed) {
        if (hkv >= num_kv_heads || int(blockIdx.x) >= work_prefix[B]) return;
    }
    const auto [q_off, q_len, k_off, kv_len, page_off, qo_off, page_group, q_tile,
                pages_per_group] = msa128_work<Fixed ? -1 : 0>(meta, work_prefix, B, plan);

    const int tid = threadIdx.x;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tid / kWarpSize);
    const int lane = tid % kWarpSize;
    const int qhead_per_kv = Fixed ? 4 : num_heads / num_kv_heads;
    const int tokens_per_cta = tBlockM / qhead_per_kv;
    const int q_row0 = q_tile * tokens_per_cta;
    if (q_row0 >= q_len) return;

    const int n_pages = (kv_len + kPageSize - 1) / kPageSize;
    const int page_begin = page_group * pages_per_group;
    int page_end = page_begin + pages_per_group;
    if (page_end > n_pages) page_end = n_pages;
    if (page_begin >= n_pages) return;

    // Per-row visible bound (clamped to kv_len) in registers; min / max over valid rows.
    uint32_t lim_reg[kTilesM];
    int lo = std::numeric_limits<int>::max();
    int hi = 0;
#pragma unroll
    for (int m = 0; m < kTilesM; ++m) {
        const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane % kMmaM);
        const int q_local = q_row0 + row / qhead_per_kv;
        uint32_t ke = 0;
        if (q_local < q_len) {
            if (Fixed || KE != nullptr) {
                ke = KE[q_off + q_local];
                if constexpr (Fixed) ke = max(0, static_cast<int>(ke));
            } else {
                const int end = q_local + qo_off + 1;
                ke = static_cast<uint32_t>(end < kv_len ? (end > 0 ? end : 0) : kv_len);
            }
            ke = ke < static_cast<uint32_t>(kv_len) ? ke : static_cast<uint32_t>(kv_len);
            lo = min(lo, static_cast<int>(ke));
            hi = max(hi, static_cast<int>(ke));
        }
        lim_reg[m] = ke;
    }
    // The limits repeat every 16 lanes.
    #pragma unroll
    for (int off = kMmaM / 2; off >= 1; off >>= 1) {
        lo = min(lo, __shfl_xor(lo, off, kWarpSize));
        hi = max(hi, __shfl_xor(hi, off, kWarpSize));
    }
    const int warp_lo = __builtin_amdgcn_readfirstlane(lo);
    const int warp_hi = __builtin_amdgcn_readfirstlane(hi);
    // All waves must take the same path through the chunk barriers.
    // An empty wave (lo=INT_MAX, hi=0) forces the masked path so it
    // participates in the barriers without reading K or doing MMACs.
    int cta_lo = warp_lo;
    int cta_hi = warp_hi;
    {
        __shared__ int2 bounds[kWarps];
        if (lane == 0) bounds[warp_idx] = {min(warp_lo, warp_hi), warp_hi};
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            cta_lo = min(cta_lo, bounds[w].x);
            cta_hi = max(cta_hi, bounds[w].y);
        }
        cta_lo = __builtin_amdgcn_readfirstlane(cta_lo);
        cta_hi = __builtin_amdgcn_readfirstlane(cta_hi);
        if (page_begin * kPageSize >= cta_hi) return;
        page_end = min(page_end, (cta_hi + kPageSize - 1) / kPageSize);
    }

    const bool is_paged = Fixed || page_ids != nullptr;
    int phys = is_paged ? page_ids[page_off + page_begin] : 0;
    const int q_stride = kHeadDim * num_heads;
    const int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_smem));

    // Keep Q in registers for every page. The first chunk's vmcnt(0)
    // drains both the Q loads and the initial K matrix load.
    half4_t A_reg[kTilesM][8];
    {
        const int dim_chunk = (lane / kMmaM) * 4;
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane % kMmaM);
            const int token_local = row / qhead_per_kv;
            const int head_local = row % qhead_per_kv;
            const int q_row = q_row0 + token_local;
            const bool row_ok = q_row < q_len;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                *reinterpret_cast<uint64_t*>(&A_reg[m][k]) = 0;
                if (row_ok) {
                    const int q_bytes =
                        ((q_off + q_row) * q_stride + (hkv * qhead_per_kv + head_local) * kHeadDim +
                         dim_chunk + k * kMmaK) * 2;
                    cp_async2_vgpr(reinterpret_cast<intx2*>(&A_reg[m][k]), A_data, q_bytes, true);
                }
            }
        }
    }

    // One MLS per warp: panel warp_idx (head-dim columns [32w, 32w+32)) of chunk c of
    // page_local. Callers only issue chunks with at least one valid row.
    auto issue_chunk = [&](int page_local, int phys, int c) {
        const scalar_t* head0;
        int row_stride;
        int row_off;
        if (is_paged) {
            if constexpr (Fixed) {
                if (static_cast<unsigned>(phys) >= static_cast<unsigned>(plan.physical_pages)) phys = 0;
            }
            head0 = B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) * kPageSize * kHeadDim;
            row_stride = kHeadDim;
            row_off = 0;
        } else {
            head0 = B_data + hkv * kHeadDim;
            row_stride = contig_k_row_stride;
            row_off = k_off + page_local * kPageSize;
        }
        const int chunk_start = c * tChunk;
        const int valid_rows = kv_len - page_local * kPageSize - chunk_start;
        vec4_uint srsrc;
        srsrc[2] = row_stride;
        srsrc[3] = inline_min_max<0, 32>(tChunk - valid_rows) << 8;
        *(uint64_t*)&srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
            head0 + static_cast<int64_t>(row_off + chunk_start) * row_stride +
            warp_idx * kV5PanelSize));
        int lds_off = warp_idx * kV5PanelBytes;
        inline_matrix_load_32x32_b16_lds_trans<0, 1>(k_smem, srsrc, lds_off, 0);
    };

    const float ninf = -std::numeric_limits<float>::infinity();
    issue_chunk(page_begin, phys, 0);

    for (int page_local = page_begin; page_local < page_end; ++page_local) {
        const int page_base = page_local * kPageSize;
        const int page_valid = min(kPageSize, cta_hi - page_base);
        const int n_chunks = (page_valid + tChunk - 1) / tChunk;
        const bool has_next_page = page_local + 1 < page_end;

        const int next_phys = is_paged && has_next_page ? page_ids[page_off + page_local + 1] : 0;
        float head_max[kTilesM];
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) head_max[m] = ninf;

        auto process_chunk = [&](int c, bool full_page) {
            const int col0 = page_base + c * tChunk;
            const bool active = full_page || col0 < warp_hi;  // wave-uniform

            // Chunk c landed in all four panels.
            flash::wait_buffer_data_arrived<true>(0);
            union_vec4_f16x2<bhalf_t> k_reg[8];
            if (active) {
                #pragma unroll
                for (int p = 0; p < kV5NumPanels; ++p) {
                    DS_READ_MATRIX_32X32_B16(k_lds_base + p * kV5PanelBytes,
                                             k_reg[p * 2].f16, k_reg[p * 2 + 1].f16, true);
                }
                flash::wait_lds_data_arrived<false>(0);
            }
            // Every warp holds chunk c in registers: the stage is free for chunk c+1.
            flash::wait_all_warp_arrived();
            if (c + 1 < (full_page ? kChunks : n_chunks)) {
                issue_chunk(page_local, phys, c + 1);
            } else if (has_next_page) {
                issue_chunk(page_local + 1, next_phys, 0);
            }
            if (!active) return;

            floatx4 C_reg[kTilesN][kTilesM];
            #pragma unroll
            for (int n = 0; n < kTilesN; ++n) {
                #pragma unroll
                for (int m = 0; m < kTilesM; ++m) C_reg[n][m] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
            #pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        #pragma unroll
                        for (int m = 0; m < kTilesM; ++m) {
                            builtin_amdgcn_mmac_bf16(
                                A_reg[m][p * 2 + k],
                                *reinterpret_cast<const half4_t*>(&k_reg[p * 2 + n].f16x4[k]),
                                C_reg[n][m]);
                        }
                    }
                }
            }

            // C_reg[n][m][j] holds column col0 + (lane >> 4) + n * 16 + j * 4.
            if (full_page || col0 + tChunk <= warp_lo) {
                #pragma unroll
                for (int m = 0; m < kTilesM; ++m) {
                    float h = max3f(head_max[m], C_reg[0][m][0], C_reg[0][m][1]);
                    h = max3f(h, C_reg[0][m][2], C_reg[0][m][3]);
                    h = max3f(h, C_reg[1][m][0], C_reg[1][m][1]);
                    head_max[m] = max3f(h, C_reg[1][m][2], C_reg[1][m][3]);
                }
            } else {
                const uint32_t col_lane = static_cast<uint32_t>(col0 + (lane >> 4));
                #pragma unroll
                for (int m = 0; m < kTilesM; ++m) {
                    float v[2][4];
                    #pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            v[n][j] = col_lane + n * kMmaN + j * 4 < lim_reg[m] ? C_reg[n][m][j] : ninf;
                        }
                    }
                    float h = max3f(head_max[m], v[0][0], v[0][1]);
                    h = max3f(h, v[0][2], v[0][3]);
                    h = max3f(h, v[1][0], v[1][1]);
                    head_max[m] = max3f(h, v[1][2], v[1][3]);
                }
            }
        };

        if (__builtin_expect(page_base + kPageSize <= cta_lo, 1)) {
            #pragma unroll
            for (int c = 0; c < kChunks; ++c) process_chunk(c, true);
        } else {
            #pragma unroll 1
            for (int c = 0; c < n_chunks; ++c) process_chunk(c, false);
        }

        // Batch the four independent xor-16 swizzles, then cross wave halves.
        float tmp[kTilesM];
        #pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            tmp[m] = __int_as_float(__builtin_amdgcn_ds_swizzle(
                __float_as_int(head_max[m]), 0x1f | (16 << 10)));
        }
        #pragma unroll
        for (int m = 0; m < kTilesM; ++m) head_max[m] = fmaxf(head_max[m], tmp[m]);
        #pragma unroll
        for (int m = 0; m < kTilesM; ++m) tmp[m] = __shfl_xor(head_max[m], 32, 64);
        #pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            const float mx = fmaxf(head_max[m], tmp[m]);
            if ((lane / kMmaM) == 0) {
                const int row = warp_idx * kRowsPerWarp + m * kMmaM + lane;
                const int q_row = q_row0 + row / qhead_per_kv;
                if (q_row < q_len) {
                    const int hq = hkv * qhead_per_kv + row % qhead_per_kv;
                    const bool valid = !Fixed || static_cast<unsigned>(phys) <
                                                  static_cast<unsigned>(plan.physical_pages);
                    D_data[msa128_score_offset<Fixed>(hq, q_off + q_row, page_local,
                                                   max_k_tiles, total_q, plan)] = valid ? mx : ninf;
                }
            }
        }
        phys = next_phys;
    }
}

#else  // !__gfx938__

template <int tBlockM, int tChunk, bool Fixed = false>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_v10(
    scalar_t*, scalar_t*, float*, const uint32_t*, const int*, const int*, const int*,
    const int, const int, const int, const int, const int, const int, Msa128FixedPlan = {}) {}

#endif  // __gfx938__

void launch_msa128_stage1_v10(
    scalar_t* q_ptr, scalar_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr, const int* page_ids,
    const int* meta, const int* work_prefix, int B, int total_work, int Hq, int Hkv,
    int contig_k_row_stride, int total_q, int max_k_tiles, hipStream_t stream) {
    if (total_work <= 0 || total_q <= 0) return;
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    msa128_stage1_page_max_v10<kPrefillBlockM, kV5Chunk><<<grid, block, 0, stream>>>(
        q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
        contig_k_row_stride, total_q, max_k_tiles);
}

// =============================================================================
// BM=256 WM=64 improved 10%
// this is v6 TFLOPS is bad (185) less than v5 single stage , next step optimized solution is use WM=64 BM=256
// v6: v5 + ping-pong, same stage toggle as qk_gemm_msa128_h4bt_topk2048_fast.
//
//   k_stage_id ^= 1  before issuing the next chunk, again before DS_READ of
//   the chunk that just landed, again after MMAC so the next iter issues into
//   the free stage. Loop wait is vmcnt(1)+barrier: the MLS just issued stays
//   in flight across DS_READ/MMAC; vmcnt(0) only on the drain.
//   Each warp issues 1 MLS (its 32x32 panel). All warps DS_READ all 4 panels,
//   so the wait's s_barrier is the cross-warp RAW fence (not a vmcnt(0)).
//
//   LDS: 2 × 8 KB = 16 KB only (causal ke in VGPR). BlockM=256 (WM=64).
//   launch_bounds minBlocks=4; may drop if VGPR-bound — check compile remarks.
// =============================================================================


#if defined(__gfx938__)

template <int tBlockM, int tChunk, int tPages, bool kBatchPair = false>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_v6(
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
    constexpr int kRowsPerWarp = tBlockM / kWarps;
    constexpr int kTilesM = kRowsPerWarp / kMmaM;
    constexpr int kTilesN = tChunk / kMmaN;
    constexpr int kChunks = kPageSize / tChunk;
    static_assert(tChunk == kV5Chunk, "v6 chunk must be 32 for MLS 32x32");
    static_assert(kChunks == 4, "v6 expects 4 chunks per page");

    // Double buffer: 2 stages, each holds 4 panels of 32x32 bf16. No boundary LDS.
    constexpr int kKStageElems = kV5NumPanels * kV5PanelElems;  // 4*32*32 = 4096
    __shared__ __align__(16) scalar_t k_smem[2 * kKStageElems];

    const int gid = static_cast<int>(blockIdx.x);
    const int hkv = static_cast<int>(blockIdx.z);
    if (hkv >= num_kv_heads) return;
    const int total_work = work_prefix[B];
    if (gid >= (kBatchPair ? total_work / 2 : total_work)) return;

    const int b = kBatchPair ? 2 * (gid / work_prefix[1]) : find_batch(work_prefix, B, gid);
    const int* r = meta + b * kMetaStride;
    const int q_off = r[kMetaQOff];
    const int q_len = kBatchPair ? 2 * r[kMetaQLen] : r[kMetaQLen];
    const int k_off = r[kMetaKOff];
    const int kv_len = r[kMetaKvLen];
    const int page_off = r[kMetaPageOff];
    const int n_q_tiles = r[kMetaNQTiles];
    const int qo_off = r[kMetaQoOff];
    const int local = kBatchPair ? gid % work_prefix[1] : gid - work_prefix[b];
    const int page_group = n_q_tiles > 0 ? local / n_q_tiles : 0;
    const int q_tile = n_q_tiles > 0 ? local % n_q_tiles : 0;

    const int tid = threadIdx.x;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tid / kWarpSize);
    const int lane = tid % kWarpSize;
    const int qhead_per_kv = num_heads / num_kv_heads;
    const int tokens_per_cta = qhead_per_kv > 0 ? tBlockM / qhead_per_kv : tBlockM;
    const int q_row0 = q_tile * tokens_per_cta;
    if (q_row0 >= q_len) return;

    // Causal / k_end bound for this lane's A rows (kTilesM=2). Was 512B LDS.
    uint32_t bnd_reg[kTilesM];
#pragma unroll
    for (int m = 0; m < kTilesM; ++m) {
        const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane % kMmaM);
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
        bnd_reg[m] = ke;
    }

    const int n_pages = (kv_len + kPageSize - 1) / kPageSize;
    int page_begin = page_group * tPages;
    int page_end = page_begin + tPages;
    if (page_end > n_pages) page_end = n_pages;
    if (page_begin >= n_pages) return;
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
        if constexpr (kBatchPair) {
            // Each sequence is causal; bounds need not be monotone across the pair.
            const int first_ke = static_cast<int>(KE[q_off + 7]);
            if (first_ke > max_ke) max_ke = first_ke;
        }
        if (page_begin * kPageSize >= max_ke) return;
    }

    const bool is_paged = page_ids != nullptr;
    const int q_stride = kHeadDim * num_heads;
    const int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_smem));

    // ---- A: HBM -> registers (identical to v5)
    half4_t A_reg[kTilesM][8];
    {
        const int dim_chunk = (lane / kMmaM) * 4;
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane % kMmaM);
            const int token_local = qhead_per_kv > 0 ? row / qhead_per_kv : row;
            const int head_local = qhead_per_kv > 0 ? row % qhead_per_kv : 0;
            const int q_row = q_row0 + token_local;
            const bool row_ok = q_row < q_len;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                *reinterpret_cast<uint64_t*>(&A_reg[m][k]) = 0;
                if (row_ok) {
                    const int q_bytes =
                        ((q_off + q_row) * q_stride +
                         (hkv * qhead_per_kv + head_local) * kHeadDim + dim_chunk +
                         k * kMmaK) * 2;
                    cp_async2_vgpr(reinterpret_cast<intx2*>(&A_reg[m][k]), A_data, q_bytes, true);
                }
            }
        }
        asm volatile("s_waitcnt vmcnt(0)");
    }

    // ---- walk the pages
    for (int page_local = page_begin; page_local < page_end; ++page_local) {
        const int page_base = page_local * kPageSize;
        const int page_valid = kv_len - page_base < kPageSize ? (kv_len - page_base) : kPageSize;
        if (page_valid <= 0) break;

        // Reuse one K page across two adjacent eight-query requests when
        // their physical pages match. Private pages retain separate passes.
        const bool pair_shared_page = !kBatchPair ||
            page_ids[page_off + page_local] == page_ids[page_off + n_pages + page_local];
        const int pair_passes = kBatchPair && !pair_shared_page ? 2 : 1;
        for (int pair_pass = 0; pair_pass < pair_passes; ++pair_pass) {
        scalar_t* B_head0;
        int b_row_stride;
        int b_row_off;
        if (is_paged) {
            const int phys = page_ids[page_off + page_local + (kBatchPair && pair_pass == 1 ? n_pages : 0)];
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
        for (int m = 0; m < kTilesM; ++m)
            head_max[m] = -std::numeric_limits<float>::infinity();

        // Fold C into head_max. Full-valid chunk: plain fmax; full-masked: skip;
        // partial (page tail / causal edge): per-col lim check.
        auto fold_chunk_max = [&](int chunk_start, const floatx4 C_reg[kTilesN][kTilesM]) {
            const int col0 = page_base + chunk_start;
            const int col1 = col0 + kV5Chunk;
#pragma unroll
            for (int m = 0; m < kTilesM; ++m) {
                const uint32_t bnd = bnd_reg[m];
                const uint32_t lim =
                    bnd < static_cast<uint32_t>(kv_len) ? bnd : static_cast<uint32_t>(kv_len);
                if (col1 <= static_cast<int>(lim)) {
#pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            head_max[m] = fmaxf(head_max[m], C_reg[n][m][j]);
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
                                head_max[m] = fmaxf(head_max[m], C_reg[n][m][j]);
                            }
                        }
                    }
                }
            }
        };

        const scalar_t* src_base = B_head0 + static_cast<int64_t>(b_row_off) * b_row_stride;

        int n_valid_chunks = (page_valid + kV5Chunk - 1) / kV5Chunk;
        if (n_valid_chunks > kChunks) {
            n_valid_chunks = kChunks;
        }
        if (n_valid_chunks <= 0) {
            continue;
        }

        // 一个 stage = 4 panel × 32×32 × 2B = 8KB。k_stage_id 已经选第几块，不要再乘 2。
        // smem 一共 16KB：stage0 @ 0，stage1 @ 8192。乘 2 后 stage1 从 16384 起，越界。
        constexpr int kKStageBytes = kKStageElems * static_cast<int>(sizeof(scalar_t));
        // 本 wave 每拍 1 条 MLS。vmcnt(1)：上一拍已落地，刚发的还在飞。
        constexpr int kMlsInFlight = 1;

        // Ping-pong stage：0 = 当前 MMAC 的 4 panel，1 = 下一拍正在飞的 4 panel。
        int k_stage_id = 0;

        // ---- prologue：发 chunk 0 进 stage 0。
        {
            constexpr int c = 0;
            const int chunk_start = c * kV5Chunk;
            const int valid_rows = page_valid - chunk_start;
            const int vr = valid_rows < kV5Chunk ? valid_rows : kV5Chunk;
            vec4_uint k_srsrc;
            k_srsrc[2] = b_row_stride;
            k_srsrc[3] = inline_min_max<0, 32>(kV5Chunk - vr) << 8;
            *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
                src_base + static_cast<int64_t>(chunk_start) * b_row_stride +
                warp_idx * kV5PanelSize));
            int lds_off = __builtin_amdgcn_readfirstlane(
                k_stage_id * kKStageBytes + warp_idx * kV5PanelBytes);
            flash::wait_all_warp_arrived();
            inline_matrix_load_32x32_b16_lds_trans<0, 1>(k_smem, k_srsrc, lds_off, 0);
        }

#pragma unroll 1
        for (int c = 0; c < n_valid_chunks - 1; ++c) {
            k_stage_id ^= 1;
            {
                const int chunk_start = (c + 1) * kV5Chunk;
                const int valid_rows = page_valid - chunk_start;
                const int vr = valid_rows < kV5Chunk ? valid_rows : kV5Chunk;
                vec4_uint k_srsrc;
                k_srsrc[2] = b_row_stride;
                k_srsrc[3] = inline_min_max<0, 32>(kV5Chunk - vr) << 8;
                *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
                    src_base + static_cast<int64_t>(chunk_start) * b_row_stride +
                    warp_idx * kV5PanelSize));
                int lds_off = __builtin_amdgcn_readfirstlane(
                    k_stage_id * kKStageBytes + warp_idx * kV5PanelBytes);
                inline_matrix_load_32x32_b16_lds_trans<0, 1>(k_smem, k_srsrc, lds_off, 0);
            }

            // 上一拍已落地；本拍还在飞。barrier 只同步 wave，不排空 vmcnt。
            // Pairing changes CTA scheduling. Preserve cross-wave MLS completion.
            flash::wait_buffer_data_arrived<true>(kBatchPair ? 0 : kMlsInFlight);

            k_stage_id ^= 1;
            {
                const int chunk_start = c * kV5Chunk;
                union_vec4_f16x2<bhalf_t> k_reg[8];
#pragma unroll
                for (int p = 0; p < kV5NumPanels; ++p) {
                    const int panel_off =
                        k_lds_base + k_stage_id * kKStageBytes + p * kV5PanelBytes;
                    DS_READ_MATRIX_32X32_B16(
                        panel_off, k_reg[p * 2].f16, k_reg[p * 2 + 1].f16, true);
                }
                flash::wait_lds_data_arrived<false>(0);
                flash::wait_all_warp_arrived();

                floatx4 C_reg[kTilesN][kTilesM];
#pragma unroll
                for (int n = 0; n < kTilesN; ++n) {
#pragma unroll
                    for (int m = 0; m < kTilesM; ++m) {
                        C_reg[n][m] = {0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
#pragma unroll
                for (int p = 0; p < kV5NumPanels; ++p) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
#pragma unroll
                        for (int n = 0; n < kTilesN; ++n) {
#pragma unroll
                            for (int m = 0; m < kTilesM; ++m) {
                                builtin_amdgcn_mmac_bf16(
                                    A_reg[m][p * 2 + k],
                                    *reinterpret_cast<const half4_t*>(&k_reg[p * 2 + n].f16x4[k]),
                                    C_reg[n][m]);
                            }
                        }
                    }
                }

                fold_chunk_max(chunk_start, C_reg);
            }
            k_stage_id ^= 1;
        }

        // ---- drain：收完最后一笔，MMAC 最后一拍。
        flash::wait_buffer_data_arrived<true>(0);
        {
            const int c = n_valid_chunks - 1;
            const int chunk_start = c * kV5Chunk;
            union_vec4_f16x2<bhalf_t> k_reg[8];
#pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
                const int panel_off =
                    k_lds_base + k_stage_id * kKStageBytes + p * kV5PanelBytes;
                DS_READ_MATRIX_32X32_B16(
                    panel_off, k_reg[p * 2].f16, k_reg[p * 2 + 1].f16, true);
            }
            flash::wait_lds_data_arrived<false>(0);

            floatx4 C_reg[kTilesN][kTilesM];
#pragma unroll
            for (int n = 0; n < kTilesN; ++n) {
#pragma unroll
                for (int m = 0; m < kTilesM; ++m) {
                    C_reg[n][m] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
#pragma unroll
            for (int p = 0; p < kV5NumPanels; ++p) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
#pragma unroll
                    for (int n = 0; n < kTilesN; ++n) {
#pragma unroll
                        for (int m = 0; m < kTilesM; ++m) {
                            builtin_amdgcn_mmac_bf16(
                                A_reg[m][p * 2 + k],
                                *reinterpret_cast<const half4_t*>(&k_reg[p * 2 + n].f16x4[k]),
                                C_reg[n][m]);
                        }
                    }
                }
            }

            fold_chunk_max(chunk_start, C_reg);
        }

#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            float mx = head_max[m];
            mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
            mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
            if ((lane / kMmaM) == 0) {
                const int row = warp_idx * kRowsPerWarp + m * kMmaM + lane;
                const int token_local = qhead_per_kv > 0 ? row / qhead_per_kv : row;
                const int head_local = qhead_per_kv > 0 ? row % qhead_per_kv : 0;
                const int q_row = q_row0 + token_local;
                if (q_row < q_len && (!kBatchPair || pair_shared_page ||
                    (q_row < 8 ? pair_pass == 0 : pair_pass == 1))) {
                    const int hq = hkv * qhead_per_kv + head_local;
                    D_data[(static_cast<int64_t>(hq) * max_k_tiles + page_local) * total_q +
                           q_off + q_row] = mx;
                }
            }
        }
        }  // pair_pass: shared page once, private pages separately.
    }
}

#else  // !__gfx938__

template <int tBlockM, int tChunk, int tPages, bool kBatchPair = false>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_v6(
    scalar_t* /*A_data*/, scalar_t* /*B_data*/, float* /*D_data*/,
    const uint32_t* /*KE*/, const int* /*page_ids*/, const int* /*meta*/,
    const int* /*work_prefix*/, const int /*B*/, const int /*num_heads*/,
    const int /*num_kv_heads*/, const int /*contig_k_row_stride*/,
    const int /*total_q*/, const int /*max_k_tiles*/) {}

#endif  // __gfx938__

void launch_msa128_stage1_v6(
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
    int block_m,
    bool batch_pair,
    hipStream_t stream) {
    if (total_work <= 0 || total_q <= 0) return;
    const dim3 grid(static_cast<unsigned>(total_work), 1, static_cast<unsigned>(Hkv));
    const dim3 block(kNumThreads);
    if (block_m == 64 && batch_pair) {
        msa128_stage1_page_max_v6<64, kV5Chunk, kPrefillPages, true><<<grid, block, 0, stream>>>(
            q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
            contig_k_row_stride, total_q, max_k_tiles);
    } else if (block_m == 64) {
        msa128_stage1_page_max_v6<64, kV5Chunk, kPrefillPages><<<grid, block, 0, stream>>>(
            q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
            contig_k_row_stride, total_q, max_k_tiles);
    } else {
    msa128_stage1_page_max_v6<kPrefillBlockM, kV5Chunk, kPrefillPages><<<grid, block, 0, stream>>>(
        q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, Hq, Hkv,
        contig_k_row_stride, total_q, max_k_tiles);
    }
}


}  // namespace

void launch_msa128_stage1_prefill_bf16_gfx938(
    int kernel, const uint16_t* q_ptr, const uint16_t* k_ptr, float* d_ptr, const uint32_t* ke_ptr,
    const int* page_ids, const int* meta, const int* work_prefix, int B, int total_work, int Hq,
    int Hkv, int contig_k_row_stride, int total_q, int max_k_tiles, int block_m, bool batch_pair,
    hipStream_t stream) {
    auto* q = const_cast<scalar_t*>(q_ptr);
    auto* k = const_cast<scalar_t*>(k_ptr);
    if (kernel == 10) {
        launch_msa128_stage1_v10(q, k, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, total_work, Hq,
                                 Hkv, contig_k_row_stride, total_q, max_k_tiles, stream);
    } else {
        launch_msa128_stage1_v6(q, k, d_ptr, ke_ptr, page_ids, meta, work_prefix, B, total_work, Hq,
                                Hkv, contig_k_row_stride, total_q, max_k_tiles, block_m, batch_pair,
                                stream);
    }
}

void launch_msa128_select_prefill_bf16(const Msa128SelectParams& p, hipStream_t stream) {
    const dim3 grid = p.grid(kPrefillBlockM / 4);
    msa128_stage1_page_max_v10<kPrefillBlockM, kV5Chunk, true>
        <<<grid, kNumThreads, 0, stream>>>(
            static_cast<uint16_t*>(p.q), static_cast<uint16_t*>(p.k), p.scores,
            reinterpret_cast<const uint32_t*>(p.ends), p.ids, nullptr, nullptr,
            p.batch, 4, 1, 128, p.batch * p.q_len, p.padded, p.plan);
}
