// MSA Stage1 page-max, FP8 (e4m3) Q/K, gfx938. Mode S2 of notes/stage1/msa128-stage1-fp8.md:
//
//   S_fp32     = mmac_fp8(Q_e4m3, K_e4m3)           fp8 x fp8 -> fp32
//   max_score  = page_max(S_fp32) * (q_scale * k_scale)
//
// q_scale / k_scale are framework scalars (fp32 device tensors of one element). They are
// applied once per output after the max, which is exact for scales > 0.
//
// =============================================================================================
// Common design (all versions)
// =============================================================================================
//   Work     grid (total_work, 1, Hkv). A CTA (256 threads = 4 warps) owns one Q tile of
//            kPrefillBlockM = 256 rows (tokens x heads of one kv head, token-major) and walks a
//            run of consecutive 128-token K pages; each warp owns 64 rows (4 m-tiles of 16).
//   MMA      v_mmac_f32_16x16x32_fp8 (4interleave). Per 32-token group one warp issues 32 MMAC
//            (2 head-dim halves x 2 k-steps x 2 n-tiles x 4 m-tiles) into fp32 accumulators.
//   Q        matrix_load_128x16_b8 (MLS) -> LDS -> DS_READ_MATRIX_64x16_B8, once per CTA, kept
//            in 8 x 4 VGPRs for every page.
//   K        a 64-token chunk (2 groups) is 4 matrix_load_64x32_b8 (MLS, rearrange, one per warp,
//            32 tokens x 64 B each) into an 8 KB LDS stage, then DS_READ_MATRIX_64x16_B8 (trans).
//   Max      the max over the page is kept per lane in head_max[4]; at the end of a page the 4
//            lanes {r, r+16, r+32, r+48} that hold the same Q row are folded and one lane stores
//            max * (q_scale * k_scale), so -inf (nothing visible) stays -inf.
//   Mask     causal / k_end bound per row. Output layout [Hq, max_k_tiles, total_q], host
//            pre-filled with -inf; pages / rows with no visible token are simply not written.
//   Column of C[n][m][j] a lane holds inside a 32-token group: (lane >> 4) * 8 + n * 4 + j.
//
// =============================================================================================
// Versions (MSA_STAGE1_FP8_KERNEL=<name>; default v8). Times: gfx938 BW1100, 72 CUs, framework
// shape 4:1 b4 q1024 kv147456 paged unless noted; "+x%" is relative to the previous row's kernel.
// =============================================================================================
//   name  LDS  occ  what it does / what it showed
//   ----  ---  ---  -----------------------------------------------------------------------
//   v1    8K   6    Port of bf16 v5. One LDS stage; per 64-token chunk: barrier, MLS, wait, DS_READ
//                   + MMAC + per-lane masked fmax. Per-lane mask branches in the hot loop.
//   v2    16K  4    Port of bf16 v6. Two LDS stages, the next chunk's MLS issued before the
//                   current chunk is consumed. 16 KB halves occupancy 6 -> 4 and, on top of the
//                   branchy v1 loop, was 5-9% SLOWER than v1.
//   v3    --   --   (removed) BN = WN = 128 (a whole page per chunk) with K loaded like Q
//                   (matrix_load_128x16). 16 KB stage, occupancy 4, 2-5% slower than v1.
//   v4    8K   6    v1 with a lean hot loop (+14-16% over v1): warp-uniform visibility (min / max
//                   bound over the warp's rows, computed once) classifies a group with ONE scalar
//                   compare: fully visible -> straight v_max3 fold, fully masked -> no DS_READ /
//                   MMAC, edge -> per-lane select; page max via inline v_max3 (no fmaxf
//                   canonicalize); group 1's DS_READ is issued after group 0's MMAC so it hides
//                   behind group 0's max. Removed ~48 exec-mask SALU ops per group.
//   v5    --   --   (removed) v4 + in-place single-buffer MLS pipeline: +16 VGPR -> occupancy 5,
//                   3-7% slower than v4; capping to occupancy 6 spilled 9 VGPRs.
//   v6    8K   6    v4 without the remaining hot-loop branches (+3-7% over v4, mostly long-kv /
//                   paged): one wave-uniform test per page; a fully visible page (the common case)
//                   runs its two chunks unrolled and straight-line, a diagonal / tail page runs a
//                   second path where every group is read and multiplied and the fold masks with a
//                   per-lane select to -inf. Both paths keep the same number of barriers. The K
//                   pointer (paged / packed) is chosen with selects.
//   v7    8K   6    v6 with fewer LDS-unit instructions (same speed as v6 within noise, ISA is
//                   cleaner): a group's 4 DS_READs share one m0 write + one s_nop (12 -> 6
//                   instructions); xor-16 steps use ds_swizzle instead of ds_bpermute; the warp
//                   bound reduce uses ds_swizzle + v_readlane.
//   v8    8K   6    v7 with the per-page / per-CTA overhead cut (+5..15% over v7; DEFAULT):
//                   * page-end fold of the 4 m-tiles done together: 4 xor-16 swizzles, one LDS
//                     wait, 4 xor-32 bpermutes, one wait (2 waits instead of 8); the output
//                     offsets are computed once per CTA (needs Hq * max_k_tiles * total_q < 2^31);
//                   * the next page's id is loaded (scalar) while the current page is computed;
//                   * pages per CTA is a runtime value from the metadata (kMetaPagesPerGroup),
//                     chosen per launch by stage1_choose_fp8_pages (MSA_STAGE1_FP8_PAGES pins it):
//                     the Q load and the CTA prologue are amortized over more pages;
//                   * pages at or past the CTA's largest visible bound are skipped (CTA-uniform);
//                   * the CTA early exit uses the largest bound over ALL rows (v1..v7 look at the
//                     last row only, which is wrong for a k_end that is not non-decreasing).
//   v9    8K   6    v8 with a shorter prologue and paired page folds. NO GAIN (-2.7%..+1.4% vs v8,
//                   mostly noise), kept only as a reference: the first Q tile's MLS is issued
//                   right after the tile is decoded (flies with the k_end loads); the warp min /
//                   max bound uses DPP row reductions + v_readlane; the CTA sync is a raw
//                   s_barrier + lgkmcnt(0); pages are processed in pairs and their two page-end
//                   folds are issued together (2 LDS waits per 2 pages). The cycle timeline
//                   showed why: the biggest prologue item (tile decode: work_prefix, find_batch,
//                   9 meta loads, integer division, 11k-20k cycles) is not touched, and the k_end
//                   loads now queue behind the Q MLS in vmcnt order, which eats the overlap.
//   v10   16K  4    v8's loop with a two-stage (ping-pong) K buffer, one barrier per chunk: after
//                   vmcnt(0) + barrier (chunk c landed, everyone done with chunk c - 1) the next
//                   chunk (or chunk 0 of the next page) is issued into the other stage and chunk c
//                   is computed, so the whole HBM latency of the K load hides behind a chunk. SLOWER
//                   than v8, kept as a reference: 0.86-0.94x of v8 on 10 of 12 shapes (framework
//                   shape 365 vs 403 TF, about v7), +2% only on two tiny shapes. 16 KB LDS means
//                   occupancy 4 (-6..7% on its own, measured); the K load wait per chunk drops from
//                   ~670 to ~280 cycles but that does not make up for it. The first version of
//                   v10 had two barriers per chunk and was 0.88-0.91x. The ablations had already
//                   said so: with occupancy 4, removing the K load, the K DS_READ and the Q load
//                   altogether is worth only +1..5% over v8.
//   *prof (debug)   v7prof / v8prof / v9prof: the same kernels with an s_memtime timeline, read
//                   through msa.cuda.msa128_stage1_fp8_profile(); output is bitwise equal.
//
// Measured what is left on the table (v8 ablations, results wrong by design, upper bounds):
//   removing the K load +3..5%, the K DS_READ +1% (!), the Q load +2..5%, the page-end
//   cross-lane fold +5.5..7.5%, 12 of 16 v_max3 per group +7..11%; all loads + fold together
//   +12..17%. Occupancy 4 instead of 6 costs 6..7% by itself, so a 16 KB double buffer breaks
//   even only if it hides nearly everything (v10 tests that).
//   MMAC and v_max3 do not overlap on this hardware (mixed stream = sum of both), and 16 max3
//   per 32-token group is the minimum for fp32 (one instruction does two compares).
//
// What changes vs the bf16 kernels:
//   MMA   mmac 16x16x32 fp8 (4interleave) instead of 16x16x16 bf16
//   Q     matrix_load_128x16_b8 -> LDS -> DS_READ_MATRIX_64x16_B8 (trans), once per CTA
//   K     matrix_load_64x32_b8 (rearrange) + DS_READ_MATRIX_64x16_B8 (trans)
//   chunk 64 tokens = 2 groups of 32 tokens x 2 head-dim halves = 4 MLS, one per warp
// Register / LDS layouts are the dense FP8 MLA tp8 set also used by the Stage3 FP8 kernels.

#include <cstdint>
#include <limits>

#include <hip/hip_runtime.h>

#include <torch/extension.h>

#include "api/msa128.h"
#include "msa128_stage1_common.cuh"
#include "msa128_stage1_launch.h"

#include "intrinsic_mls_ds_b8.h"

// Debug profile counters of the v7prof instantiation (sums over all waves of a launch).
// Read / reset through msa128_stage1_fp8_profile(). Global scope: the host pass needs the symbol.
constexpr int kFp8ProfSlots = 24;
__device__ unsigned long long msa128_stage1_fp8_prof_buf[kFp8ProfSlots];

namespace {

constexpr int kRowsPerWarp = kPrefillBlockM / kWarps;  // 64
constexpr int kTilesM = kRowsPerWarp / kMmaM;            // 4
constexpr int kGroupTokens = 32;                         // tokens per MMA group
constexpr int kChunkTokens = 64;                         // 2 groups, one stage
constexpr int kChunksPerPage = kPageSize / kChunkTokens; // 2
constexpr int kSlotBytes = 32 * 64;                      // 32 tokens x 64B (half head-dim)
constexpr int kStageBytes = 4 * kSlotBytes;              // 4 warps, one MLS each
constexpr int kQSlotBytes = 16 * kHeadDim;               // 16 rows x 128B
constexpr uint32_t kKRearrangeBit = 0x40000u;
static_assert(kQSlotBytes == kSlotBytes, "Q staging reuses the per-warp K slot");
template <int kVersion>
constexpr int fp8_smem_bytes() {
    return (kVersion == 2 || kVersion == 10 ? 2 : 1) * kStageBytes;
}

#if defined(__gfx938__)

// One MLS per warp: warp w loads group g = w >> 1, head-dim half = w & 1 of the chunk
// into slot w of `stage`. The MLS must never be empty on gfx938, so an all-masked group
// is loaded as "1 valid row" from the chunk start (always in bounds); its data is never
// consumed.
__device__ __forceinline__ void issue_k_chunk(
    int8_t* smem, const uint8_t* page_base_ptr, int row_stride,
    int chunk_start, int page_valid, int warp_idx, int stage) {
    const int g = warp_idx >> 1;
    const int half = warp_idx & 1;
    const int rows_g = page_valid - chunk_start - g * kGroupTokens;
    const int valid = rows_g < 1 ? 1 : (rows_g > kGroupTokens ? kGroupTokens : rows_g);
    const int row0 = chunk_start + (rows_g > 0 ? g * kGroupTokens : 0);
    vec4_uint srsrc;
    srsrc[2] = static_cast<uint32_t>(row_stride);
    srsrc[3] = (static_cast<uint32_t>(kGroupTokens - valid) << 8) + kKRearrangeBit;
    *(uint64_t*)&srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(
        page_base_ptr + static_cast<int64_t>(row0) * row_stride + half * 64));
    const int lds_off = __builtin_amdgcn_readfirstlane(stage * kStageBytes + warp_idx * kSlotBytes);
    inline_matrix_load_64x32_b8_lds_rearrange<0, 1>(smem, srsrc, lds_off, 0);
}

// One 32-token group: DS_READ both head-dim halves, 16 fp8 MMA per m-tile, fold into
// head_max. slot_addr is the LDS byte address of this group's half-0 slot (half 1 follows).
__device__ __forceinline__ void compute_group(
    const union_vec16_fp8 (&q_reg)[kTilesM][2],
    int slot_addr,
    float (&head_max)[kTilesM],
    const uint32_t (&bnd_reg)[kTilesM],
    int col0, int kv_len, int lane) {
    union_vec16_fp8 k_regs[2][2];  // [half][n]
    DS_READ_MATRIX_64x16_B8(slot_addr,                  k_regs[0][0].i32x4, true)
    DS_READ_MATRIX_64x16_B8(slot_addr + 1024,           k_regs[0][1].i32x4, true)
    DS_READ_MATRIX_64x16_B8(slot_addr + kSlotBytes,        k_regs[1][0].i32x4, true)
    DS_READ_MATRIX_64x16_B8(slot_addr + kSlotBytes + 1024, k_regs[1][1].i32x4, true)
    flash::wait_lds_data_arrived<false>(0);

    vec4_fp32 C[2][kTilesM];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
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
                for (int m = 0; m < kTilesM; ++m) {
                    C[n][m] = mmac_4interleave_b8<int8_t, float>(
                        q_reg[m][h].i8x8[kk], k_regs[h][n].i8x8[kk], C[n][m]);
                }
            }
        }
    }

    // Full-visible group: plain fmax. Fully masked: skip. Edge (page tail / causal): per column.
    const int col_lane = col0 + ((lane >> 4) << 3);
#pragma unroll
    for (int m = 0; m < kTilesM; ++m) {
        const uint32_t bnd = bnd_reg[m];
        const uint32_t lim =
            bnd < static_cast<uint32_t>(kv_len) ? bnd : static_cast<uint32_t>(kv_len);
        if (col0 + kGroupTokens <= static_cast<int>(lim)) {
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

__device__ __forceinline__ void compute_chunk(
    const union_vec16_fp8 (&q_reg)[kTilesM][2],
    int stage_addr,
    float (&head_max)[kTilesM],
    const uint32_t (&bnd_reg)[kTilesM],
    int page_base, int chunk_start, int page_valid, int kv_len, int lane) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        if (page_valid - chunk_start - g * kGroupTokens > 0) {
            compute_group(q_reg, stage_addr + g * 2 * kSlotBytes, head_max, bnd_reg,
                          page_base + chunk_start + g * kGroupTokens, kv_len, lane);
        }
    }
}

// ---- v4 helpers ---------------------------------------------------------------------------

// DS_READ one 32-token group of the v1 (64x32 rearranged) layout: [half][n].
__device__ __forceinline__ void ds_read_group(int slot_addr, union_vec16_fp8 (&k)[2][2]) {
    DS_READ_MATRIX_64x16_B8(slot_addr,                     k[0][0].i32x4, true)
    DS_READ_MATRIX_64x16_B8(slot_addr + 1024,              k[0][1].i32x4, true)
    DS_READ_MATRIX_64x16_B8(slot_addr + kSlotBytes,        k[1][0].i32x4, true)
    DS_READ_MATRIX_64x16_B8(slot_addr + kSlotBytes + 1024, k[1][1].i32x4, true)
}

__device__ __forceinline__ void mma_group(
    const union_vec16_fp8 (&q_reg)[kTilesM][2], const union_vec16_fp8 (&k)[2][2],
    vec4_fp32 (&C)[2][kTilesM]) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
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
                for (int m = 0; m < kTilesM; ++m) {
                    C[n][m] = mmac_4interleave_b8<int8_t, float>(
                        q_reg[m][h].i8x8[kk], k[h][n].i8x8[kk], C[n][m]);
                }
            }
        }
    }
}

// full: every column of the group is visible to every valid row of the warp (wave-uniform).
// Otherwise columns at or past the row's bound are replaced by -inf (select, no branch).
// Column of C[n][m][j] in the v1 layout: col0 + (lane >> 4) * 8 + n * 4 + j.
__device__ __forceinline__ void fold_group(
    const vec4_fp32 (&C)[2][kTilesM], float (&head_max)[kTilesM],
    const uint32_t (&lim_reg)[kTilesM], int col0, int lane, bool full) {
    if (full) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            float h = max3f(head_max[m], C[0][m][0], C[0][m][1]);
            h = max3f(h, C[0][m][2], C[0][m][3]);
            h = max3f(h, C[1][m][0], C[1][m][1]);
            head_max[m] = max3f(h, C[1][m][2], C[1][m][3]);
        }
        return;
    }
    const float ninf = -std::numeric_limits<float>::infinity();
    const uint32_t col_lane = static_cast<uint32_t>(col0 + ((lane >> 4) << 3));
#pragma unroll
    for (int m = 0; m < kTilesM; ++m) {
        float v[2][4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[n][j] = col_lane + n * 4 + j < lim_reg[m] ? C[n][m][j] : ninf;
            }
        }
        float h = max3f(head_max[m], v[0][0], v[0][1]);
        h = max3f(h, v[0][2], v[0][3]);
        h = max3f(h, v[1][0], v[1][1]);
        head_max[m] = max3f(h, v[1][2], v[1][3]);
    }
}

// One 64-token chunk (2 groups) of v4. warp_lo / warp_hi: min / max visible bound over the
// warp's valid rows (wave-uniform, SGPR).
__device__ __forceinline__ void compute_chunk_v4(
    const union_vec16_fp8 (&q_reg)[kTilesM][2], int stage_addr, float (&head_max)[kTilesM],
    const uint32_t (&lim_reg)[kTilesM], int page_base, int chunk_start, int page_valid,
    int warp_lo, int warp_hi, int lane) {
    const int col0_0 = page_base + chunk_start;
    const int col0_1 = col0_0 + kGroupTokens;
    const bool act0 = page_valid - chunk_start > 0 && col0_0 < warp_hi;
    const bool act1 = page_valid - chunk_start - kGroupTokens > 0 && col0_1 < warp_hi;
    union_vec16_fp8 k0[2][2];
    union_vec16_fp8 k1[2][2];
    vec4_fp32 C[2][kTilesM];
    if (act0) {
        ds_read_group(stage_addr, k0);
        flash::wait_lds_data_arrived<false>(0);
        mma_group(q_reg, k0, C);
    }
    if (act1) {
        ds_read_group(stage_addr + 2 * kSlotBytes, k1);  // in flight during group 0's max
    }
    if (act0) {
        fold_group(C, head_max, lim_reg, col0_0, lane, col0_0 + kGroupTokens <= warp_lo);
    }
    if (act1) {
        flash::wait_lds_data_arrived<false>(0);
        mma_group(q_reg, k1, C);
        fold_group(C, head_max, lim_reg, col0_1, lane, col0_1 + kGroupTokens <= warp_lo);
    }
}

// ---- v7 helpers ---------------------------------------------------------------------------

// One group's 4 DS_READs (same layout as ds_read_group) behind a single m0 write + s_nop.
__device__ __forceinline__ void ds_read_group_x4(int slot_addr, union_vec16_fp8 (&k)[2][2]) {
    asm volatile(
        "s_add_u32 m0, %4, 0x80000000\n\t"
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %1, m0 offset:1024 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %2, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %3, m0 offset:3072 element:0x1 row:0x3 col:0x1 alt:0x0\n"
        : "=v"(k[0][0].i32x4), "=v"(k[0][1].i32x4), "=v"(k[1][0].i32x4), "=v"(k[1][1].i32x4)
        : "s"(slot_addr)
        : "m0");
}
static_assert(kSlotBytes == 2048, "ds_read_group_x4 hard-codes the slot offsets");

// ds_swizzle bit-mask mode: lane i reads lane i ^ X within its 32-lane group.
template <int kXor>
__device__ __forceinline__ int swizzle_xor(int v) {
    static_assert(kXor > 0 && kXor < 32, "ds_swizzle bit-mask mode stays inside 32 lanes");
    return __builtin_amdgcn_ds_swizzle(v, 0x1F | (kXor << 10));
}
template <int kXor>
__device__ __forceinline__ float swizzle_xor(float v) {
    return __int_as_float(swizzle_xor<kXor>(__float_as_int(v)));
}

// ---- v6 helpers ---------------------------------------------------------------------------

// kFull: every column of the group is visible to every valid row of the warp. Otherwise
// columns at or past the row's bound become -inf by select (covers causal edges, fully
// masked groups and the page tail, whose LDS slot may hold stale data).
template <bool kFull>
__device__ __forceinline__ void fold_group_v6(
    const vec4_fp32 (&C)[2][kTilesM], float (&head_max)[kTilesM],
    const uint32_t (&lim_reg)[kTilesM], int col0, int lane) {
    if constexpr (kFull) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            float h = max3f(head_max[m], C[0][m][0], C[0][m][1]);
            h = max3f(h, C[0][m][2], C[0][m][3]);
            h = max3f(h, C[1][m][0], C[1][m][1]);
            head_max[m] = max3f(h, C[1][m][2], C[1][m][3]);
        }
    } else {
        const float ninf = -std::numeric_limits<float>::infinity();
        const uint32_t col_lane = static_cast<uint32_t>(col0 + ((lane >> 4) << 3));
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            float v[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[n][j] = col_lane + n * 4 + j < lim_reg[m] ? C[n][m][j] : ninf;
                }
            }
            float h = max3f(head_max[m], v[0][0], v[0][1]);
            h = max3f(h, v[0][2], v[0][3]);
            h = max3f(h, v[1][0], v[1][1]);
            head_max[m] = max3f(h, v[1][2], v[1][3]);
        }
    }
}

// One 64-token chunk, both groups unconditionally. Group 1's DS_READ overlaps group 0's fold.
// kX4: v7 batched DS_READ.
template <bool kFull, bool kX4 = false>
__device__ __forceinline__ void compute_chunk_v6(
    const union_vec16_fp8 (&q_reg)[kTilesM][2], int stage_addr, float (&head_max)[kTilesM],
    const uint32_t (&lim_reg)[kTilesM], int col0, int lane) {
    union_vec16_fp8 k0[2][2];
    union_vec16_fp8 k1[2][2];
    vec4_fp32 C[2][kTilesM];
    if constexpr (kX4) ds_read_group_x4(stage_addr, k0); else ds_read_group(stage_addr, k0);
    flash::wait_lds_data_arrived<false>(0);
    mma_group(q_reg, k0, C);
    if constexpr (kX4) {
        ds_read_group_x4(stage_addr + 2 * kSlotBytes, k1);
    } else {
        ds_read_group(stage_addr + 2 * kSlotBytes, k1);
    }
    fold_group_v6<kFull>(C, head_max, lim_reg, col0, lane);
    flash::wait_lds_data_arrived<false>(0);
    mma_group(q_reg, k1, C);
    fold_group_v6<kFull>(C, head_max, lim_reg, col0 + kGroupTokens, lane);
}

// ---- v9 helpers ---------------------------------------------------------------------------

// min / max over the 16 lanes of each DPP row, then over the 4 rows with v_readlane. No LDS.
// s_nop 1: a VALU result must age 2 wait states before a DPP instruction reads it.
__device__ __forceinline__ void warp_min_max_dpp(int lo, int hi, int& warp_lo, int& warp_hi) {
    int a, b;
    asm volatile(
        "s_nop 1\n\t"
        "v_min_i32_dpp %0, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_i32_dpp %1, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "s_nop 1\n\t"
        "v_min_i32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_i32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "s_nop 1\n\t"
        "v_min_i32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
        "v_max_i32_dpp %1, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
        "s_nop 1\n\t"
        "v_min_i32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf\n\t"
        "v_max_i32_dpp %1, %1, %1 row_mirror row_mask:0xf bank_mask:0xf\n\t"
        "s_nop 1\n"
        : "=&v"(a), "=&v"(b) : "v"(lo), "v"(hi));
    warp_lo = min(min(__builtin_amdgcn_readlane(a, 0), __builtin_amdgcn_readlane(a, 16)),
                  min(__builtin_amdgcn_readlane(a, 32), __builtin_amdgcn_readlane(a, 48)));
    warp_hi = max(max(__builtin_amdgcn_readlane(b, 0), __builtin_amdgcn_readlane(b, 16)),
                  max(__builtin_amdgcn_readlane(b, 32), __builtin_amdgcn_readlane(b, 48)));
}

// Page-end fold + store of N consecutive pages at once: all N * 4 xor-16 swizzles, one LDS wait,
// all xor-32 bpermutes, one LDS wait, then the stores. Only lanes with out_off >= 0 store.
template <int N>
__device__ __forceinline__ void fold_store_pages(
    float (&hm)[N][kTilesM], const int (&out_off)[kTilesM], float* D_data, int page0,
    int total_q, float scale) {
    float t[N][kTilesM];
#pragma unroll
    for (int n = 0; n < N; ++n) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) t[n][m] = swizzle_xor<16>(hm[n][m]);
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) hm[n][m] = fmaxf(hm[n][m], t[n][m]);
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) t[n][m] = __shfl_xor(hm[n][m], 32, 64);
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float* page_out = D_data + static_cast<int64_t>(page0 + n) * total_q;
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            float mx = fmaxf(hm[n][m], t[n][m]);
            if (out_off[m] >= 0) {
                if (mx != -std::numeric_limits<float>::infinity()) mx *= scale;
                page_out[out_off[m]] = mx;
            }
        }
    }
}

// ---- v7prof: cycle timeline of the v7 loop (debug only) ------------------------------------
//
// Timestamps (s_memtime, shader clock) are taken only where the loop already waits
// (lgkmcnt(0) / vmcnt(0) + barrier), so they do not break the DS_READ / MMAC overlap.
// Every mark charges the time since the previous mark to one slot, so the slots partition the
// wave's whole lifetime (kTotal) exactly.
enum ProfSlot {
    kPfPrologue = 0,   // kernel entry .. first page: metadata, bounds, Q load
    kPfPageFold = 1,   // per page: cross-lane max + store
    kPfBar1 = 2,       // chunk start -> after the chunk's first barrier (waiting for slower warps)
    kPfMls = 3,        // MLS issue + vmcnt(0) + second barrier (K landed in LDS)
    kPfDs0 = 4,        // group 0 DS_READ issue + lgkmcnt(0)
    kPfMid = 5,        // group 0 MMAC + fold + group 1 DS_READ wait
    kPfTail = 6,       // group 1 MMAC + fold
    kPfSlowChunk = 7,  // whole chunk on the diagonal / tail slow path
    kPfNFast = 8,      // counts
    kPfNSlow = 9,
    kPfNPages = 10,
    kPfTotal = 11,     // wave lifetime
    kPfNWaves = 12,
    kPfTimerCost = 13,  // cost of one back-to-back timestamp read
    // prologue split (v9prof; slot 0, kPfPrologue, is used by v7prof / v8prof)
    kPfMeta = 14,       // kernel entry -> tile decided (+ first Q MLS issue in v9)
    kPfBounds = 15,     // k_end loads, per-row bounds, warp min / max
    kPfCtaSync = 16,    // page range + CTA-wide max (shared write, barrier, read)
    kPfSetup = 17,      // first page id + output offsets
    kPfQLoad = 18       // Q: DS_READ of tile 0 + tiles 1..3 (issue, wait, DS_READ, wait)
};

struct Prof {
    unsigned int acc[kFp8ProfSlots];  // per-wave sums stay far below 2^32 cycles
    unsigned long long t_prev;
    unsigned long long t_start;
    __device__ __forceinline__ void start() {
#pragma unroll
        for (int i = 0; i < kFp8ProfSlots; ++i) acc[i] = 0;
        const unsigned long long a = __builtin_readcyclecounter();
        const unsigned long long b = __builtin_readcyclecounter();
        acc[kPfTimerCost] = static_cast<unsigned int>(b - a);
        t_start = t_prev = b;
    }
    __device__ __forceinline__ void mark(int slot) {
        const unsigned long long t = __builtin_readcyclecounter();
        acc[slot] += static_cast<unsigned int>(t - t_prev);
        t_prev = t;
    }
    __device__ __forceinline__ void count(int slot, int n = 1) { acc[slot] += n; }
    __device__ __forceinline__ void flush(int lane) {
        acc[kPfTotal] = static_cast<unsigned int>(__builtin_readcyclecounter() - t_start);
        acc[kPfNWaves] = 1;
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < kFp8ProfSlots; ++i)
                atomicAdd(&msa128_stage1_fp8_prof_buf[i], static_cast<unsigned long long>(acc[i]));
        }
    }
};

// compute_chunk_v6<kFull, true> with timestamps between the stages.
template <bool kFull>
__device__ __forceinline__ void compute_chunk_prof(
    const union_vec16_fp8 (&q_reg)[kTilesM][2], int stage_addr, float (&head_max)[kTilesM],
    const uint32_t (&lim_reg)[kTilesM], int col0, int lane, Prof& prof) {
    union_vec16_fp8 k0[2][2];
    union_vec16_fp8 k1[2][2];
    vec4_fp32 C[2][kTilesM];
    ds_read_group_x4(stage_addr, k0);
    flash::wait_lds_data_arrived<false>(0);
    prof.mark(kPfDs0);
    mma_group(q_reg, k0, C);
    ds_read_group_x4(stage_addr + 2 * kSlotBytes, k1);
    fold_group_v6<kFull>(C, head_max, lim_reg, col0, lane);
    flash::wait_lds_data_arrived<false>(0);
    prof.mark(kPfMid);
    mma_group(q_reg, k1, C);
    fold_group_v6<kFull>(C, head_max, lim_reg, col0 + kGroupTokens, lane);
    prof.mark(kPfTail);
}

// compute_chunk_prof reads an explicit stage address already; v10 passes the stage it alternates.
template <bool kFull>
__device__ __forceinline__ void compute_chunk_prof_at(
    const union_vec16_fp8 (&q_reg)[kTilesM][2], int stage_addr, float (&head_max)[kTilesM],
    const uint32_t (&lim_reg)[kTilesM], int col0, int lane, Prof& prof) {
    compute_chunk_prof<kFull>(q_reg, stage_addr, head_max, lim_reg, col0, lane, prof);
}

template <int kVersion, bool kProf = false>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_fp8(
    const uint8_t* A_data,
    const uint8_t* B_data,
    float* D_data,
    const uint32_t* KE,
    const int* page_ids,
    const int* meta,
    const int* work_prefix,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const int B,
    const int num_heads,
    const int num_kv_heads,
    const int contig_k_row_stride,
    const int total_q,
    const int max_k_tiles) {
    __shared__ __align__(16) int8_t k_smem[fp8_smem_bytes<kVersion>()];
    Prof prof;
    if constexpr (kProf) prof.start();

    const int gid = static_cast<int>(blockIdx.x);
    const int hkv = static_cast<int>(blockIdx.z);
    if (hkv >= num_kv_heads) return;
    const int total_work = work_prefix[B];
    if (gid >= total_work) return;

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
    const int tokens_per_cta = kPrefillBlockM / qhead_per_kv;
    const int q_row0 = q_tile * tokens_per_cta;
    if (q_row0 >= q_len) return;

    const int64_t q_stride = static_cast<int64_t>(kHeadDim) * num_heads;
    const int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_smem));
    const int q_rows_total = (q_len - q_row0) * qhead_per_kv;
    // v9: MLS of Q tile m into this warp's 2 KB slot of the (still idle) K stage. Rows of a
    // group are contiguous 128B rows (host guarantees Hkv == 1 or qph % 16 == 0). A group with
    // no valid row is loaded as one valid row from row 0 of the CTA.
    auto q_issue = [&](int m) {
        const int row_start = warp_idx * kRowsPerWarp + m * kMmaM;
        const int left = q_rows_total - row_start;
        const int valid = left < 1 ? 1 : (left > kMmaM ? kMmaM : left);
        const int row = left > 0 ? row_start : 0;
        const int token_local = row / qhead_per_kv;
        const int head_local = row % qhead_per_kv;
        const uint8_t* q_ptr = A_data +
            static_cast<int64_t>(q_off + q_row0 + token_local) * q_stride +
            (hkv * qhead_per_kv + head_local) * kHeadDim;
        vec4_uint q_srsrc;
        q_srsrc[2] = kHeadDim;
        q_srsrc[3] = static_cast<uint32_t>(kMmaM - valid) << 8;
        *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(q_ptr));
        const int lds_off = __builtin_amdgcn_readfirstlane(warp_idx * kQSlotBytes);
        inline_matrix_load_128x16_b8_lds_trans<0, 1>(k_smem, q_srsrc, lds_off, 0);
    };
    if constexpr (kVersion == 9) q_issue(0);  // flies together with the k_end loads below
    if constexpr (kProf) prof.mark(kPfMeta);

    // Causal / k_end bound for this lane's A rows.
    uint32_t bnd_reg[kTilesM];
#pragma unroll
    for (int m = 0; m < kTilesM; ++m) {
        const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane % kMmaM);
        const int q_local = q_row0 + row / qhead_per_kv;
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

    // v4: per-row bound clamped to kv_len, and its min / max over the warp's valid rows.
    uint32_t lim_reg[kTilesM];
    int warp_lo = 0;
    int warp_hi = 0;
    if constexpr (kVersion == 4 || kVersion == 6 || kVersion >= 7) {
        int lo = std::numeric_limits<int>::max();
        int hi = 0;
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane % kMmaM);
            const uint32_t lim = bnd_reg[m] < static_cast<uint32_t>(kv_len)
                                     ? bnd_reg[m] : static_cast<uint32_t>(kv_len);
            lim_reg[m] = lim;
            if (q_row0 + row / qhead_per_kv < q_len) {  // rows past q_len are never written
                lo = min(lo, static_cast<int>(lim));
                hi = max(hi, static_cast<int>(lim));
            }
        }
        if constexpr (kVersion == 9) {
            warp_min_max_dpp(lo, hi, warp_lo, warp_hi);
        } else if constexpr (kVersion >= 7) {
            // Inside each 32-lane half with ds_swizzle, then across halves with v_readlane.
            lo = min(lo, swizzle_xor<16>(lo)); hi = max(hi, swizzle_xor<16>(hi));
            lo = min(lo, swizzle_xor<8>(lo));  hi = max(hi, swizzle_xor<8>(hi));
            lo = min(lo, swizzle_xor<4>(lo));  hi = max(hi, swizzle_xor<4>(hi));
            lo = min(lo, swizzle_xor<2>(lo));  hi = max(hi, swizzle_xor<2>(hi));
            lo = min(lo, swizzle_xor<1>(lo));  hi = max(hi, swizzle_xor<1>(hi));
            warp_lo = min(__builtin_amdgcn_readlane(lo, 0), __builtin_amdgcn_readlane(lo, 32));
            warp_hi = max(__builtin_amdgcn_readlane(hi, 0), __builtin_amdgcn_readlane(hi, 32));
        } else {
#pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                lo = min(lo, __shfl_xor(lo, off, kWarpSize));
                hi = max(hi, __shfl_xor(hi, off, kWarpSize));
            }
            warp_lo = __builtin_amdgcn_readfirstlane(lo);
            warp_hi = __builtin_amdgcn_readfirstlane(hi);
        }
    }

    if constexpr (kProf) prof.mark(kPfBounds);
    const int n_pages = (kv_len + kPageSize - 1) / kPageSize;
    const int pages_per_cta = kVersion >= 8 ? r[kMetaPagesPerGroup] : kPrefillPages;
    const int page_begin = page_group * pages_per_cta;
    int page_end = page_begin + pages_per_cta;
    if (page_end > n_pages) page_end = n_pages;
    if (page_begin >= n_pages) {
        if constexpr (kVersion == 9) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // Q MLS
        return;
    }
    if constexpr (kVersion >= 8) {
        // CTA-wide largest visible bound (v1..v7 assume the tile's last row has it, which does
        // not hold for an arbitrary k_end and silently skips page groups). Every return above
        // depends only on blockIdx, so all warps reach this barrier.
        // v10 has no spare LDS (2 x 8 KB is exactly the 16 KB that still gives occupancy 4), so it
        // exchanges the four ints in stage 1: idle until chunk 1's MLS, which is issued after a
        // barrier that every warp reaches only once it has read these values.
        int* warp_hi_smem;
        if constexpr (kVersion == 10) {
            warp_hi_smem = reinterpret_cast<int*>(k_smem + kStageBytes);
        } else {
            __shared__ int warp_hi_arr[kWarps];
            warp_hi_smem = warp_hi_arr;
        }
        if (lane == 0) warp_hi_smem[warp_idx] = warp_hi;
        if constexpr (kVersion == 9) {
            // Raw barrier: __syncthreads would also drain the Q MLS still in flight. The
            // ds_write is not ordered by s_barrier, so lgkmcnt(0) first.
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            flash::wait_all_warp_arrived();
            asm volatile("" ::: "memory");
        } else {
            __syncthreads();
        }
        int cta_hi = warp_hi_smem[0];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) cta_hi = max(cta_hi, warp_hi_smem[w]);
        if (page_begin * kPageSize >= cta_hi) {
            if constexpr (kVersion == 9) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            return;
        }
        // Pages at or past the CTA's largest visible bound see no token in any row: their max is
        // -inf, which the host already wrote. Skipping them is uniform across the CTA (barriers
        // stay matched) and keeps a big page count from wasting work on the causal frontier.
        const int visible_pages = (cta_hi + kPageSize - 1) / kPageSize;
        if (page_end > visible_pages) page_end = visible_pages;
    } else {
        const int last_q_raw = q_row0 + (kPrefillBlockM - 1) / qhead_per_kv;
        const int last_q = last_q_raw < q_len ? last_q_raw : q_len - 1;
        int max_ke = 0;
        if (last_q >= 0) {
            max_ke = static_cast<int>(
                KE != nullptr ? KE[q_off + last_q]
                              : static_cast<uint32_t>(
                                    last_q + qo_off + 1 < kv_len
                                        ? (last_q + qo_off + 1 > 0 ? last_q + qo_off + 1 : 0)
                                        : kv_len));
        }
        if (page_begin * kPageSize >= max_ke) return;
    }

    if constexpr (kProf) prof.mark(kPfCtaSync);
    const float scale = q_scale_ptr[0] * k_scale_ptr[0];
    const bool is_paged = page_ids != nullptr;

    // ---- Q: HBM -> LDS (MLS, one 16-row group per call) -> VGPR, kept for every page.
    // Rows of a group are contiguous 128B rows (host guarantees Hkv == 1 or qph % 16 == 0).
    // A group with no valid row is loaded as one valid row from row 0 of the CTA.
    // v8: id of the first page (consumed after the Q load) and per-lane output offsets.
    // out_off[m] = (hq * max_k_tiles) * total_q + q_off + q_row for the lanes that store row m
    // (lane < 16 and q_row < q_len), -1 otherwise; page p adds p * total_q. Needs
    // Hq * max_k_tiles * total_q < 2^31, checked by the launcher.
    int next_phys = 0;
    int out_off[kTilesM];
    if constexpr (kVersion >= 8) {
        next_phys = *(is_paged ? page_ids + page_off + page_begin : meta);
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            const int row = warp_idx * kRowsPerWarp + m * kMmaM + (lane & (kMmaM - 1));
            const int q_row = q_row0 + row / qhead_per_kv;
            const int hq = hkv * qhead_per_kv + row % qhead_per_kv;
            const bool ok = lane < kMmaM && q_row < q_len;
            out_off[m] = ok ? static_cast<int>((static_cast<int64_t>(hq) * max_k_tiles) * total_q +
                                               q_off + q_row)
                            : -1;
        }
    }
    if constexpr (kProf) prof.mark(kPfSetup);
    union_vec16_fp8 q_reg[kTilesM][2];
    if constexpr (kVersion == 9) {
        // Tile 0 was issued at the top; tiles 1..3 reuse the same slot, one after the other.
        const int q_lds = k_lds_base + warp_idx * kQSlotBytes;
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            if (m > 0) q_issue(m);
            flash::wait_buffer_data_arrived<false>(0);
            DS_READ_MATRIX_64x16_B8(q_lds,        q_reg[m][0].i32x4, true)
            DS_READ_MATRIX_64x16_B8(q_lds + 1024, q_reg[m][1].i32x4, true)
            flash::wait_lds_data_arrived<false>(0);
        }
    } else {
        const int rows_total = (q_len - q_row0) * qhead_per_kv;
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            const int row_start = warp_idx * kRowsPerWarp + m * kMmaM;
            const int left = rows_total - row_start;
            const int valid = left < 1 ? 1 : (left > kMmaM ? kMmaM : left);
            const int row = left > 0 ? row_start : 0;
            const int token_local = row / qhead_per_kv;
            const int head_local = row % qhead_per_kv;
            const uint8_t* q_ptr = A_data +
                static_cast<int64_t>(q_off + q_row0 + token_local) * q_stride +
                (hkv * qhead_per_kv + head_local) * kHeadDim;
            vec4_uint q_srsrc;
            q_srsrc[2] = kHeadDim;
            q_srsrc[3] = static_cast<uint32_t>(kMmaM - valid) << 8;
            *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(q_ptr));
            const int lds_off = __builtin_amdgcn_readfirstlane(warp_idx * kQSlotBytes);
            inline_matrix_load_128x16_b8_lds_trans<0, 1>(k_smem, q_srsrc, lds_off, 0);
            flash::wait_buffer_data_arrived<false>(0);
            const int q_lds = k_lds_base + lds_off;
            DS_READ_MATRIX_64x16_B8(q_lds,        q_reg[m][0].i32x4, true)
            DS_READ_MATRIX_64x16_B8(q_lds + 1024, q_reg[m][1].i32x4, true)
            flash::wait_lds_data_arrived<false>(0);
        }
    }

    if constexpr (kProf) {
        if constexpr (kVersion == 9) prof.mark(kPfQLoad); else prof.mark(kPfPrologue);
    }

    // v10: stage `kst` toggles with every chunk, across pages. Chunk 0 of the first page goes into
    // stage 0 here; every later chunk is issued one chunk ahead (see the page loop). The Q staging
    // area (stage 0) is free: Q is fully in registers, and the barrier below orders it.
    int kst = 0;
    if constexpr (kVersion == 10) {
        const uint8_t* p0;
        int s0;
        const int phys0 = next_phys;
        p0 = is_paged ? B_data + (static_cast<int64_t>(phys0) * num_kv_heads + hkv) * kPageSize * kHeadDim
                      : B_data + hkv * kHeadDim +
                            static_cast<int64_t>(k_off + page_begin * kPageSize) * contig_k_row_stride;
        s0 = is_paged ? kHeadDim : contig_k_row_stride;
        const int pv0 = kv_len - page_begin * kPageSize < kPageSize ? kv_len - page_begin * kPageSize
                                                                     : kPageSize;
        // Stage 0 doubled as the Q staging area: every warp must have finished its Q DS_READs.
        flash::wait_all_warp_arrived();
        issue_k_chunk(k_smem, p0, s0, 0, pv0, warp_idx, 0);
    }

    constexpr int kStep = kVersion == 9 ? 2 : 1;  // v9: two pages share one page-end fold
    for (int pl0 = page_begin; pl0 < page_end; pl0 += kStep) {
      float hm_pair[kStep][kTilesM];
#pragma unroll
      for (int sub = 0; sub < kStep; ++sub) {
        const int page_local = pl0 + sub;
        if (sub > 0 && page_local >= page_end) break;  // uniform
        const int page_base = page_local * kPageSize;
        // page_local < page_end <= n_pages, so the page holds at least one token.
        const int page_valid = kv_len - page_base < kPageSize ? (kv_len - page_base) : kPageSize;

        const uint8_t* page_ptr;
        int row_stride;
        if constexpr (kVersion >= 8) {
            const int phys = next_phys;
            // Prefetch the next page's id (scalar load, consumed one page later).
            const int nxt = page_local + 1 < page_end ? page_local + 1 : page_local;
            next_phys = *(is_paged ? page_ids + page_off + nxt : meta);
            const uint8_t* paged_ptr =
                B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) * kPageSize * kHeadDim;
            const uint8_t* packed_ptr = B_data + hkv * kHeadDim +
                                        static_cast<int64_t>(k_off + page_base) * contig_k_row_stride;
            page_ptr = is_paged ? paged_ptr : packed_ptr;
            row_stride = is_paged ? kHeadDim : contig_k_row_stride;
        } else if constexpr (kVersion == 6 || kVersion == 7) {
            // Branch-free: read the page id through a valid dummy address when packed.
            const int* pid = is_paged ? page_ids + page_off + page_local : meta;
            const int phys = *pid;
            const uint8_t* paged_ptr =
                B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) * kPageSize * kHeadDim;
            const uint8_t* packed_ptr = B_data + hkv * kHeadDim +
                                        static_cast<int64_t>(k_off + page_base) * contig_k_row_stride;
            page_ptr = is_paged ? paged_ptr : packed_ptr;
            row_stride = is_paged ? kHeadDim : contig_k_row_stride;
        } else if (is_paged) {
            const int phys = page_ids[page_off + page_local];
            page_ptr = B_data + (static_cast<int64_t>(phys) * num_kv_heads + hkv) *
                                    kPageSize * kHeadDim;
            row_stride = kHeadDim;
        } else {
            page_ptr = B_data + hkv * kHeadDim +
                       static_cast<int64_t>(k_off + page_base) * contig_k_row_stride;
            row_stride = contig_k_row_stride;
        }

        float (&head_max)[kTilesM] = hm_pair[sub];
#pragma unroll
        for (int m = 0; m < kTilesM; ++m) {
            head_max[m] = -std::numeric_limits<float>::infinity();
        }

        int n_chunks = (page_valid + kChunkTokens - 1) / kChunkTokens;
        if (n_chunks > kChunksPerPage) n_chunks = kChunksPerPage;

        if constexpr (kVersion == 10) {
            // Ping-pong schedule, ONE barrier per chunk. Chunk c of this page is already in flight
            // in stage kst (issued one iteration earlier; the very first one in the prologue).
            //   1. vmcnt(0) + barrier: only this warp's MLS of chunk c is outstanding (chunk c + 1
            //      is not issued yet), so vmcnt(0) is exact and, after the barrier, every warp's
            //      slot of chunk c is in LDS. The barrier also proves that every warp has finished
            //      computing chunk c - 1, i.e. the OTHER stage is no longer read by anyone.
            //   2. issue chunk c + 1 (or chunk 0 of the next page) into the other stage;
            //   3. compute chunk c, which hides the whole HBM latency of the MLS just issued.
            // (A first version used two barriers per chunk, issue / vmcnt(1) / second barrier: it
            // was 10-13% slower than v8; the second barrier was not needed.)
            const uint8_t* next_ptr = page_ptr;
            int next_stride = row_stride;
            int next_valid = page_valid;
            const bool has_next_page = page_local + 1 < page_end;
            if (has_next_page) {
                const int pn = page_local + 1;
                next_ptr = is_paged
                    ? B_data + (static_cast<int64_t>(next_phys) * num_kv_heads + hkv) * kPageSize * kHeadDim
                    : B_data + hkv * kHeadDim +
                          static_cast<int64_t>(k_off + pn * kPageSize) * contig_k_row_stride;
                next_stride = is_paged ? kHeadDim : contig_k_row_stride;
                next_valid = kv_len - pn * kPageSize < kPageSize ? kv_len - pn * kPageSize : kPageSize;
            }
            const bool fast = page_base + kPageSize <= warp_lo;  // wave-uniform
#pragma unroll 1
            for (int c = 0; c < n_chunks; ++c) {
                const bool last_chunk = c + 1 >= n_chunks;
                if constexpr (kProf) prof.mark(kPfBar1);
                flash::wait_buffer_data_arrived<true>(0);  // chunk c landed + everyone done with c - 1
                if constexpr (kProf) prof.mark(kPfMls);
                if (!last_chunk) {
                    issue_k_chunk(k_smem, page_ptr, row_stride, (c + 1) * kChunkTokens, page_valid,
                                  warp_idx, kst ^ 1);
                } else if (has_next_page) {
                    issue_k_chunk(k_smem, next_ptr, next_stride, 0, next_valid, warp_idx, kst ^ 1);
                }
                const int cur_addr = k_lds_base + kst * kStageBytes;
                if (fast) {
                    if constexpr (kProf) {
                        compute_chunk_prof_at<true>(q_reg, cur_addr, head_max, lim_reg,
                                                    page_base + c * kChunkTokens, lane, prof);
                        prof.count(kPfNFast);
                    } else {
                        compute_chunk_v6<true, true>(q_reg, cur_addr, head_max, lim_reg,
                                                     page_base + c * kChunkTokens, lane);
                    }
                } else {
                    compute_chunk_v6<false, true>(q_reg, cur_addr, head_max, lim_reg,
                                                  page_base + c * kChunkTokens, lane);
                    if constexpr (kProf) {
                        prof.mark(kPfSlowChunk);
                        prof.count(kPfNSlow);
                    }
                }
                kst ^= 1;
            }
        } else if constexpr (kVersion == 6 || kVersion >= 7) {
            constexpr bool kX4 = kVersion >= 7;
            if (__builtin_expect(page_base + kPageSize <= warp_lo, 1)) {
                // Whole page visible to the warp: page_valid == 128, two chunks, straight-line.
#pragma unroll
                for (int c = 0; c < kChunksPerPage; ++c) {
                    flash::wait_all_warp_arrived();
                    if constexpr (kProf) prof.mark(kPfBar1);
                    issue_k_chunk(k_smem, page_ptr, row_stride, c * kChunkTokens, kPageSize,
                                  warp_idx, 0);
                    flash::wait_buffer_data_arrived<true>(0);
                    if constexpr (kProf) {
                        prof.mark(kPfMls);
                        compute_chunk_prof<true>(q_reg, k_lds_base, head_max, lim_reg,
                                                 page_base + c * kChunkTokens, lane, prof);
                        prof.count(kPfNFast);
                    } else {
                        compute_chunk_v6<true, kX4>(q_reg, k_lds_base, head_max, lim_reg,
                                                    page_base + c * kChunkTokens, lane);
                    }
                }
            } else {
#pragma unroll 1
                for (int c = 0; c < n_chunks; ++c) {
                    flash::wait_all_warp_arrived();
                    issue_k_chunk(k_smem, page_ptr, row_stride, c * kChunkTokens, page_valid,
                                  warp_idx, 0);
                    flash::wait_buffer_data_arrived<true>(0);
                    compute_chunk_v6<false, kX4>(q_reg, k_lds_base, head_max, lim_reg,
                                            page_base + c * kChunkTokens, lane);
                    if constexpr (kProf) {
                        prof.mark(kPfSlowChunk);
                        prof.count(kPfNSlow);
                    }
                }
            }
        } else if constexpr (kVersion == 4) {
            // v1 schedule (issue, drain, barrier, consume), leaner compute.
#pragma unroll 1
            for (int c = 0; c < n_chunks; ++c) {
                const int chunk_start = c * kChunkTokens;
                flash::wait_all_warp_arrived();
                issue_k_chunk(k_smem, page_ptr, row_stride, chunk_start, page_valid, warp_idx, 0);
                flash::wait_buffer_data_arrived<true>(0);
                compute_chunk_v4(q_reg, k_lds_base, head_max, lim_reg, page_base, chunk_start,
                                 page_valid, warp_lo, warp_hi, lane);
            }
        } else if constexpr (kVersion == 1) {
            // v1: issue, drain, barrier, consume. The leading barrier keeps a fast warp
            // from overwriting the stage while a slow one still DS_READs it (and, on the
            // first chunk, from overwriting the Q staging area).
#pragma unroll 1
            for (int c = 0; c < n_chunks; ++c) {
                const int chunk_start = c * kChunkTokens;
                flash::wait_all_warp_arrived();
                issue_k_chunk(k_smem, page_ptr, row_stride, chunk_start, page_valid, warp_idx, 0);
                flash::wait_buffer_data_arrived<true>(0);
                compute_chunk(q_reg, k_lds_base, head_max, bnd_reg, page_base, chunk_start,
                              page_valid, kv_len, lane);
            }
        } else {
            // v2: chunk c+1 is in flight while chunk c is consumed. One MLS per warp is
            // outstanding, so vmcnt(1) means "the previous chunk has landed".
            int stage = 0;
            flash::wait_all_warp_arrived();
            issue_k_chunk(k_smem, page_ptr, row_stride, 0, page_valid, warp_idx, 0);
#pragma unroll 1
            for (int c = 0; c < n_chunks - 1; ++c) {
                stage ^= 1;
                issue_k_chunk(k_smem, page_ptr, row_stride, (c + 1) * kChunkTokens, page_valid,
                              warp_idx, stage);
                flash::wait_buffer_data_arrived<true>(1);
                stage ^= 1;
                compute_chunk(q_reg, k_lds_base + stage * kStageBytes, head_max, bnd_reg,
                              page_base, c * kChunkTokens, page_valid, kv_len, lane);
                stage ^= 1;
            }
            flash::wait_buffer_data_arrived<true>(0);
            compute_chunk(q_reg, k_lds_base + stage * kStageBytes, head_max, bnd_reg, page_base,
                          (n_chunks - 1) * kChunkTokens, page_valid, kv_len, lane);
        }

        if constexpr (kVersion != 9) {
        // Each MMA spreads one Q row across lanes {r, r+16, r+32, r+48}; fold those.
        if constexpr (kVersion == 8 || kVersion == 10) {
            // All four m-tiles together: 4 independent swizzles (one wait), then 4 bpermutes
            // (one wait). Only lanes with out_off >= 0 store; -inf stays -inf.
            float t[kTilesM];
#pragma unroll
            for (int m = 0; m < kTilesM; ++m) t[m] = swizzle_xor<16>(head_max[m]);
#pragma unroll
            for (int m = 0; m < kTilesM; ++m) head_max[m] = fmaxf(head_max[m], t[m]);
#pragma unroll
            for (int m = 0; m < kTilesM; ++m) t[m] = __shfl_xor(head_max[m], 32, 64);
            float* page_out = D_data + static_cast<int64_t>(page_local) * total_q;
#pragma unroll
            for (int m = 0; m < kTilesM; ++m) {
                float mx = fmaxf(head_max[m], t[m]);
                if (out_off[m] >= 0) {
                    if (mx != -std::numeric_limits<float>::infinity()) mx *= scale;
                    page_out[out_off[m]] = mx;
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < kTilesM; ++m) {
                float mx = head_max[m];
                if constexpr (kVersion == 7) {
                    mx = fmaxf(mx, swizzle_xor<16>(mx));  // xor 32 crosses the swizzle group
                } else {
                    mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
                }
                mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
                if ((lane / kMmaM) == 0) {
                    const int row = warp_idx * kRowsPerWarp + m * kMmaM + lane;
                    const int q_row = q_row0 + row / qhead_per_kv;
                    if (q_row < q_len) {
                        const int hq = hkv * qhead_per_kv + row % qhead_per_kv;
                        // Keep -inf (nothing visible) as -inf.
                        if (mx != -std::numeric_limits<float>::infinity()) mx *= scale;
                        D_data[(static_cast<int64_t>(hq) * max_k_tiles + page_local) * total_q +
                               q_off + q_row] = mx;
                    }
                }
            }
        }
        if constexpr (kProf) {
            prof.mark(kPfPageFold);
            prof.count(kPfNPages);
        }
        }
      }  // sub
      if constexpr (kVersion == 9) {
        const int n_sub = page_end - pl0 < kStep ? page_end - pl0 : kStep;  // uniform
        if (n_sub == 2) {
            fold_store_pages<2>(hm_pair, out_off, D_data, pl0, total_q, scale);
        } else {
            fold_store_pages<1>(reinterpret_cast<float (&)[1][kTilesM]>(hm_pair), out_off, D_data,
                                pl0, total_q, scale);
        }
        if constexpr (kProf) {
            prof.mark(kPfPageFold);
            prof.count(kPfNPages, n_sub);
        }
      }
    }
    if constexpr (kProf) prof.flush(lane);
}

#else  // !__gfx938__: stub so the fatbinary links; the host never launches fp8 elsewhere.

template <int kVersion, bool kProf = false>
__global__ void __launch_bounds__(kNumThreads, 4)
msa128_stage1_page_max_fp8(
    const uint8_t*, const uint8_t*, float*, const uint32_t*, const int*, const int*,
    const int*, const float*, const float*, const int, const int, const int, const int,
    const int, const int) {}

#endif  // __gfx938__

}  // namespace

void launch_msa128_stage1_prefill_fp8_gfx938(
    int version,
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
    auto launch = [&](auto kernel) {
        kernel<<<grid, block, 0, stream>>>(
            q_ptr, k_ptr, d_ptr, ke_ptr, page_ids, meta, work_prefix, q_scale, k_scale, B, Hq,
            Hkv, contig_k_row_stride, total_q, max_k_tiles);
    };
    if (version == kStage1Fp8V1) {
        launch(msa128_stage1_page_max_fp8<1>);
    } else if (version == kStage1Fp8V2) {
        launch(msa128_stage1_page_max_fp8<2>);
    } else if (version == kStage1Fp8V4) {
        launch(msa128_stage1_page_max_fp8<4>);
    } else if (version == kStage1Fp8V6) {
        launch(msa128_stage1_page_max_fp8<6>);
    } else if (version == kStage1Fp8V7) {
        launch(msa128_stage1_page_max_fp8<7>);
    } else if (version == kStage1Fp8V7Prof) {
        launch(msa128_stage1_page_max_fp8<7, true>);
    } else if (version == kStage1Fp8V10 || version == kStage1Fp8V10Prof) {
        TORCH_CHECK(static_cast<int64_t>(Hq) * max_k_tiles * total_q < (int64_t{1} << 31),
                    "fp8 Stage1 v10 needs Hq * max_k_tiles * total_q < 2^31");
        if (version == kStage1Fp8V10) {
            launch(msa128_stage1_page_max_fp8<10>);
        } else {
            launch(msa128_stage1_page_max_fp8<10, true>);
        }
    } else if (version == kStage1Fp8V9 || version == kStage1Fp8V9Prof) {
        TORCH_CHECK(static_cast<int64_t>(Hq) * max_k_tiles * total_q < (int64_t{1} << 31),
                    "fp8 Stage1 v9 needs Hq * max_k_tiles * total_q < 2^31");
        if (version == kStage1Fp8V9) {
            launch(msa128_stage1_page_max_fp8<9>);
        } else {
            launch(msa128_stage1_page_max_fp8<9, true>);
        }
    } else if (version == kStage1Fp8V8 || version == kStage1Fp8V8Prof) {
        TORCH_CHECK(static_cast<int64_t>(Hq) * max_k_tiles * total_q < (int64_t{1} << 31),
                    "fp8 Stage1 v8 needs Hq * max_k_tiles * total_q < 2^31");
        if (version == kStage1Fp8V8) {
            launch(msa128_stage1_page_max_fp8<8>);
        } else {
            launch(msa128_stage1_page_max_fp8<8, true>);
        }
    } else {
        TORCH_CHECK(false, "unknown Stage1 fp8 kernel version ", version);
    }
}

// Debug: per-launch-accumulated cycle counters of the v7prof kernel (see ProfSlot). Returns
// int64[16] and optionally zeroes them.
at::Tensor msa128_stage1_fp8_profile(bool reset) {
    TORCH_CHECK(hipDeviceSynchronize() == hipSuccess, "device sync failed");
    unsigned long long host[kFp8ProfSlots];
    TORCH_CHECK(hipMemcpyFromSymbol(host, HIP_SYMBOL(msa128_stage1_fp8_prof_buf), sizeof(host)) ==
                    hipSuccess, "profile read failed");
    auto out = torch::empty({kFp8ProfSlots}, torch::kInt64);
    for (int i = 0; i < kFp8ProfSlots; ++i) out.data_ptr<int64_t>()[i] = static_cast<int64_t>(host[i]);
    if (reset) {
        unsigned long long zeros[kFp8ProfSlots] = {};
        TORCH_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(msa128_stage1_fp8_prof_buf), zeros, sizeof(zeros)) ==
                        hipSuccess, "profile reset failed");
    }
    return out;
}
