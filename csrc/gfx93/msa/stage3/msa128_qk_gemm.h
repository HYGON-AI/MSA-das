#pragma once

// MSA 128/128 QK GEMM helpers (global scope, same as the DSA originals).
//
// Every function here is MSA-only. The two qk_gemm_prefetch_v_mls_ds_576_512_
// nopage_64_new_q* helpers are carried along because the MSA kernels dispatch
// through them and upstream master-aicc no longer has them; they are not used
// by any DSA path and do not shadow anything there.

#include "gfx93/prefill/sparse/dsa_mls/legacy/include/mla/gfx938/mla_pv_gemm_utils_mls_ds.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/mla/gfx938/mla_qk_gemm_utils_mls_ds.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/static_switch.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/intrinsic_mls_ds.h"
#include "gfx93/msa/common/msa_utils.h"

// MSA 128 Q prefetch. Sibling of prefetch_q_to_lds_mls_ds_576_512 in
// mla_qk_gemm_utils_mls_ds.h; the MSA kernels call this variant, which drops
// the wait_all_warp_arrived() barrier and is only valid when the caller has
// already ordered Q against the previous PV pass.
template<int kHeadDim, int kBlockM, int kBlockK, int WARP_M, typename Element, bool Is_even_MN>
__forceinline__ __device__ void  prefetch_q_to_lds_mls_ds_576_512_1(
        vec4_uint q_ptr,
        Element* q_lds,
        int warp_id,
        int seqlen_q_stride,
        int max_seq_q_offset=0) {

    // 编译期可知变量
    constexpr int WARP_NUM        = kBlockM / WARP_M;
    constexpr int Q_LDS_LOAD_NUM  = (kBlockM * kBlockK) / (16 * 32);
    constexpr int Q_LOAD_REQUESTS = Q_LDS_LOAD_NUM / WARP_NUM;
    constexpr int ELEMENT_BYTES   = sizeof(Element);

    // LDS 起始地址
    int q_lds_base = reinterpret_cast<size_t>(q_lds);

    // MLS
    vec4_uint q_srsrc;
    vec4_uint q_srsrc2;

    q_srsrc[2] = seqlen_q_stride;
    q_srsrc[3] = 0;
    q_srsrc2[2] = seqlen_q_stride;
    q_srsrc2[3] = 0;
    int stage_id = 0;
    {
        int k_loop = 0;
        *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(*(uint64_t*)&q_ptr + (k_loop * kBlockK + warp_id * 16 * seqlen_q_stride) * ELEMENT_BYTES);
        *(uint64_t*)&q_srsrc2 = VA_LIMIT_BITS(*(uint64_t*)&q_ptr + (k_loop * kBlockK + warp_id * 16 * seqlen_q_stride + 32) * ELEMENT_BYTES);
        
        int lds_offset = (stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
        int lds_offset2 = (stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
        inline_matrix_load_32x16_b16_lds_trans<0, 1>(q_lds, q_srsrc, lds_offset, 0);
        inline_matrix_load_32x16_b16_lds_trans<0, 1>(q_lds, q_srsrc2, lds_offset2, 0);
    }
}


template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 64) * (kHeadDim / kBlockK)],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride_k,
        int batch_stride_v,
        int max_seq_q_offset=0) {

    // Simplify
    static_assert (kBlockK == 64 and "To simplify, only kBlockK = 32 is supported!");
    static_assert (WARP_M == 16 and "To simplify, only WARP_M = 16 is supported!");
    static_assert (WARP_N == 64 and "To simplify, only WARP_N = 64 is supported!");
    constexpr int WARP_NUM        = kBlockM / WARP_M;
    constexpr int kHeadDim_OPT       = 32;
    constexpr int Q_LDS_LOAD_NUM  = (kBlockM * kBlockK) / (16 * 32);
    constexpr int Q_LOAD_REQUESTS = Q_LDS_LOAD_NUM / WARP_NUM;
    constexpr int K_LDS_LOAD_NUM  = (kHeadDim_OPT * WARP_N) / (32 * 16);
    constexpr int K_LOAD_REQUESTS = K_LDS_LOAD_NUM / WARP_NUM;
    constexpr int ELEMENT_BYTES   = sizeof(Element);
    constexpr int WARP_NUM_M = 1; 
    constexpr int WARP_NUM_N = 4;
    int warp_id_m = warp_id / WARP_NUM_N;
    int warp_id_n = warp_id % WARP_NUM_N;

    // 计算 q_lds,k_lds 的起始偏移量
    int q_lds_base = reinterpret_cast<size_t>(q_lds);

    int tid = threadIdx.x % 64;
    // MLS
    vec4_uint q_srsrc;
    vec4_uint q_srsrc2;

    q_srsrc[2] = __seqlen_q_stride;
    q_srsrc2[2] = __seqlen_q_stride;

    q_srsrc[3] = 0; 
    q_srsrc2[3] = 0;

    int q_stage_id = 0;

    if constexpr (STAGES == 2) {
        q_stage_id ^= 1;
    }

    {   
        for(int k_loop = 1; k_loop < (kHeadDim / kBlockK); ++k_loop) {
            
            {
                uint64_t q_base_addr;
                int seqlen_q_stride;
                int kloop_true;
                if constexpr (Is_FlashMLA) {
                    q_srsrc[2] = __seqlen_q_stride;
                    q_base_addr = *(uint64_t*)&q_ptr;
                    seqlen_q_stride = __seqlen_q_stride;
                    kloop_true = k_loop;
                } else {
                    q_srsrc[2] = (k_loop >= 2) ? seqlen_qv_stride : __seqlen_q_stride;
                    q_base_addr = (k_loop >= 2) ? *(uint64_t*)&qv_ptr : *(uint64_t*)&q_ptr;
                    seqlen_q_stride = (k_loop >= 2) ? seqlen_qv_stride : __seqlen_q_stride;
                    kloop_true = (k_loop >= 2) ? (k_loop - 2) : (k_loop);
                }

                *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(q_base_addr + (kloop_true * kBlockK + warp_id * 16 * seqlen_q_stride) * ELEMENT_BYTES);
                *(uint64_t*)&q_srsrc2 = VA_LIMIT_BITS(q_base_addr + (kloop_true * kBlockK + warp_id * 16 * seqlen_q_stride + 32) * ELEMENT_BYTES);
                // int nm_filter = inline_min_max<0,16>(16 * warp_id + 16 - max_seq_q_offset);
                // q_srsrc[3] = max_seq_q_offset % kBlockM == 0 ? 0: nm_filter << 8;
                int lds_offset = (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
                int lds_offset2 = (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
                flash::wait_all_warp_arrived();
                inline_matrix_load_32x16_b16_lds_trans<0, 1>(q_lds, q_srsrc, lds_offset, 0);
                inline_matrix_load_32x16_b16_lds_trans<0, 1>(q_lds, q_srsrc2, lds_offset2, 0);
            }

            // 不对称MLS指令
            flash::wait_buffer_data_arrived<true>(Q_LOAD_REQUESTS);
            
            q_stage_id ^= 1;

            // Q DS
            {
                int q_lds_load_offset = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
                int q_lds_load_offset2 = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
                DS_READ_MATRIX_32X16_B16(q_lds_load_offset, q_reg[(k_loop-1) * 2 + 0].f16, true);  
                DS_READ_MATRIX_32X16_B16(q_lds_load_offset2, q_reg[(k_loop-1) * 2 + 1].f16, true);  
            }

            // Wait DS
            flash::wait_lds_data_arrived<false>(0);
        }

        // 等回最后的q_panel
        flash::wait_buffer_data_arrived<false>(0);

        // Q DS
        q_stage_id ^= 1;
        {
            int q_lds_load_offset = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
            int q_lds_load_offset2 = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
            DS_READ_MATRIX_32X16_B16(q_lds_load_offset, q_reg[(kHeadDim / kBlockK - 1) * 2 + 0].f16, true);  
            DS_READ_MATRIX_32X16_B16(q_lds_load_offset2, q_reg[(kHeadDim / kBlockK - 1) * 2 + 1].f16, true);  
        }

        // Wait DS
        flash::wait_lds_data_arrived<false>(0);
    }
}

template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q_1(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 64) * (kHeadDim / kBlockK)],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride_k,
        int batch_stride_v,
        int max_seq_q_offset=0) {

    // Simplify
    static_assert (kBlockK == 64 and "To simplify, only kBlockK = 32 is supported!");
    static_assert (WARP_M == 16 and "To simplify, only WARP_M = 16 is supported!");
    static_assert (WARP_N == 64 and "To simplify, only WARP_N = 64 is supported!");
    constexpr int WARP_NUM        = kBlockM / WARP_M;
    constexpr int kHeadDim_OPT       = 32;
    constexpr int Q_LDS_LOAD_NUM  = (kBlockM * kBlockK) / (16 * 32);
    constexpr int Q_LOAD_REQUESTS = Q_LDS_LOAD_NUM / WARP_NUM;
    constexpr int K_LDS_LOAD_NUM  = (kHeadDim_OPT * WARP_N) / (32 * 16);
    constexpr int K_LOAD_REQUESTS = K_LDS_LOAD_NUM / WARP_NUM;
    constexpr int ELEMENT_BYTES   = sizeof(Element);
    constexpr int WARP_NUM_M = 1; 
    constexpr int WARP_NUM_N = 4;
    int warp_id_m = warp_id / WARP_NUM_N;
    int warp_id_n = warp_id % WARP_NUM_N;

    // 计算 q_lds,k_lds 的起始偏移量
    int q_lds_base = reinterpret_cast<size_t>(q_lds);

    int tid = threadIdx.x % 64;
    // MLS
    vec4_uint q_srsrc;
    vec4_uint q_srsrc2;

    q_srsrc[2] = __seqlen_q_stride;
    q_srsrc2[2] = __seqlen_q_stride;

    q_srsrc[3] = 0; 
    q_srsrc2[3] = 0;

    int q_stage_id = 0;

    if constexpr (STAGES == 2) {
        q_stage_id ^= 1;
    }

    {   
        for(int k_loop = 1; k_loop < (kHeadDim / kBlockK); ++k_loop) {
            
            {
                uint64_t q_base_addr;
                int seqlen_q_stride;
                int kloop_true;
                if constexpr (Is_FlashMLA) {
                    q_srsrc[2] = __seqlen_q_stride;
                    q_base_addr = *(uint64_t*)&q_ptr;
                    seqlen_q_stride = __seqlen_q_stride;
                    kloop_true = k_loop;
                } else {
                    q_srsrc[2] = (k_loop >= 2) ? seqlen_qv_stride : __seqlen_q_stride;
                    q_base_addr = (k_loop >= 2) ? *(uint64_t*)&qv_ptr : *(uint64_t*)&q_ptr;
                    seqlen_q_stride = (k_loop >= 2) ? seqlen_qv_stride : __seqlen_q_stride;
                    kloop_true = (k_loop >= 2) ? (k_loop - 2) : (k_loop);
                }

                *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(q_base_addr + (kloop_true * kBlockK + warp_id * 16 * seqlen_q_stride) * ELEMENT_BYTES);
                *(uint64_t*)&q_srsrc2 = VA_LIMIT_BITS(q_base_addr + (kloop_true * kBlockK + warp_id * 16 * seqlen_q_stride + 32) * ELEMENT_BYTES);
                // int nm_filter = inline_min_max<0,16>(16 * warp_id + 16 - max_seq_q_offset);
                // q_srsrc[3] = max_seq_q_offset % kBlockM == 0 ? 0: nm_filter << 8;
                int lds_offset = (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
                int lds_offset2 = (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
                // flash::wait_all_warp_arrived();
                inline_matrix_load_32x16_b16_lds_trans<0, 1>(q_lds, q_srsrc, lds_offset, 0);
                inline_matrix_load_32x16_b16_lds_trans<0, 1>(q_lds, q_srsrc2, lds_offset2, 0);
            }

            // 不对称MLS指令
            flash::wait_buffer_data_arrived<false>(Q_LOAD_REQUESTS);
            
            q_stage_id ^= 1;

            // Q DS
            {
                int q_lds_load_offset = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
                int q_lds_load_offset2 = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
                DS_READ_MATRIX_32X16_B16(q_lds_load_offset, q_reg[(k_loop-1) * 2 + 0].f16, true);  
                DS_READ_MATRIX_32X16_B16(q_lds_load_offset2, q_reg[(k_loop-1) * 2 + 1].f16, true);  
            }

            // Wait DS
            flash::wait_lds_data_arrived<false>(0);
        }

        // 等回最后的q_panel
        flash::wait_buffer_data_arrived<false>(0);

        // Q DS
        q_stage_id ^= 1;
        {
            int q_lds_load_offset = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64) * ELEMENT_BYTES;
            int q_lds_load_offset2 = q_lds_base + (q_stage_id * kBlockM * kBlockK + warp_id * 16 * 64 + 16 * 32) * ELEMENT_BYTES;
            DS_READ_MATRIX_32X16_B16(q_lds_load_offset, q_reg[(kHeadDim / kBlockK - 1) * 2 + 0].f16, true);  
            DS_READ_MATRIX_32X16_B16(q_lds_load_offset2, q_reg[(kHeadDim / kBlockK - 1) * 2 + 1].f16, true);  
        }

        // Wait DS
        flash::wait_lds_data_arrived<false>(0);
    }
}

template<bool NeedIndexGuard, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_nopage_64_new_777_topk2048_fast(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr,
        Element* v_faker,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride_k,
        int batch_stride_v,
        int n_loop,
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    static_assert (kBlockK == 64,  "MSA128 QK: kBlockK must be 64 (hardcoded at call site)");
    static_assert (WARP_M == 16,   "MSA128 QK: only WARP_M = 16 is supported");
    static_assert (WARP_N == 64,   "MSA128 QK: only WARP_N = 64 is supported");
    static_assert (kHeadDim == 128,"MSA128 QK: only kHeadDim = 128 is supported");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int STAGE_ELEMS = 16 * 64;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int K_LOAD_REQUESTS = 1;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    int index_topk[4];
    index_topk[0] = index_ptr[(n_loop * 64) + 0 * 16 + (tid / 4)];
    index_topk[1] = index_ptr[(n_loop * 64) + 1 * 16 + (tid / 4)];
    index_topk[2] = index_ptr[(n_loop * 64) + 2 * 16 + (tid / 4)];
    index_topk[3] = index_ptr[(n_loop * 64) + 3 * 16 + (tid / 4)];

    index_topk[0] = flash::msa128_nonneg_index(index_topk[0]);
    index_topk[1] = flash::msa128_nonneg_index(index_topk[1]);
    index_topk[2] = flash::msa128_nonneg_index(index_topk[2]);
    index_topk[3] = flash::msa128_nonneg_index(index_topk[3]);

    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);

    for (int i = 3; i >= 0; i--) {
        int g_offset_v = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16
                       + index_topk[i] * seqlen_k_stride * ELEMENT_BYTES / 4;
        int k_stage_id = 0;

        // Prologue: load K[64:128] into stage 0（777 先 load 最后一段）
        {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (k_stage_id * STAGE_ELEMS + warp_id * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 32 + warp_id * 16;
            flash::wait_all_warp_arrived();
            if (warp_id < 2) {
                inline_buffer_load_dwordx4_lds(k_lds, k_ptr, lds_offset, g_offset_s, g_offset_v);
            }
        }

        if constexpr (STAGES == 2) {
            k_stage_id ^= 1;
        }

        // Issue K[0:64] into the other stage，和 777 一样先发下一趟再 wait 上一趟
        {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (k_stage_id * STAGE_ELEMS + warp_id * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 0 + warp_id * 16;
            flash::wait_all_warp_arrived();
            if (warp_id < 2) {
                inline_buffer_load_dwordx4_lds(k_lds, k_ptr, lds_offset, g_offset_s, g_offset_v);
            }
        }

        flash::wait_buffer_data_arrived<true>(K_LOAD_REQUESTS);

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[2].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[3].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }

        flash::wait_buffer_data_arrived<true>(0);

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[0].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
    }

    {
        const int col_idx_offset = n_loop * 64 + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    if (index_ptr[col_idx_base + vec_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<bool NeedIndexGuard, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_h4_topk2048_fast(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr_base,           // no head offset; head_offset added inside per sub-iter
        Element* v_faker,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_lds_base,            // per-CTA base (no warp offset)
        int batch_stride_k,
        int batch_stride_v,
        int n_loop,
        int k_head_stride,              // stride from head h to head h+1 in K, in elements
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    static_assert (kBlockK == 64,  "MSA128 QK: kBlockK must be 64 (hardcoded at call site)");
    static_assert (WARP_M == 16,   "MSA128 QK: only WARP_M = 16 is supported");
    static_assert (WARP_N == 64,   "MSA128 QK: only WARP_N = 64 is supported");
    static_assert (kHeadDim == 128,"MSA128 QK: only kHeadDim = 128 is supported");
    static_assert (kBlockN == 64 || kBlockN == 128, "MSA128 QK: only kBlockN in {64,128} is supported");
    // Token-group count: each MMA tile covers 16 KV tokens along N, so we need
    // kBlockN / 16 groups per QK helper call. Original was 4 groups (kBlockN=64).
    constexpr int N_GROUPS = kBlockN / 16;
    static_assert (N_GROUPS == 4 || N_GROUPS == 8, "MSA128 QK: N_GROUPS must be 4 or 8");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int STAGE_ELEMS = 16 * 64;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_K_BYTES = 2 * STAGE_BYTES;       // per-head slot: 8KB (2 stages × half-headdim)
    constexpr int INDEX_H_STRIDE = 256;                 // ints per head in index_lds

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);

    // Warp k contributes headdim[k*32..k*32+32] of every head using ONE dwordx4 issue per sub-iter.
    // A single dwordx4 issue covers 16 tokens × 32 headdim (each lane 8 bf16 = 16B; 4 lanes per token).
    // Which (stage, col_part) that maps to inside a head slot depends on warp_id:
    //   warp 0 → stage 1 (headdim 0..63),  col_part 0 → g_offset_s = 0
    //   warp 1 → stage 1,                  col_part 1 → g_offset_s = 16 dwords (= headdim 32 offset)
    //   warp 2 → stage 0 (headdim 64..127),col_part 0 → g_offset_s = 32 dwords
    //   warp 3 → stage 0,                  col_part 1 → g_offset_s = 48 dwords
    const int k_stage_id_of_warp = (warp_id < 2) ? 1 : 0;
    const int col_part_of_warp   = (warp_id < 2) ? warp_id : (warp_id - 2);
    const int base_g_offset_s    = (k_stage_id_of_warp == 1 ? 0 : 32) + col_part_of_warp * 16;
    const bool is_stage0_owner   = (warp_id >= 2);   // warp 2/3 own stage 0 (headdim [64..127])

    // Issue this warp's 4 dwordx4 loads (one per h_load 0..3) into the head-h_load slot.
    // Used twice per token-group: once by stage-0 owners, once by stage-1 owners (ping-pong).
    // -1 padding: clamp only the row VGPR (v_max). LDS keeps -1 for the score mask below.
    auto issue_4_loads = [&](int i_group) {
        #pragma unroll
        for (int h_load = 0; h_load < 4; ++h_load) {
            int* index_ptr_h = index_lds_base + h_load * INDEX_H_STRIDE;
            int idx_raw = index_ptr_h[(n_loop * kBlockN) + i_group * 16 + (tid / 4)];
            int idx = flash::msa128_nonneg_index(idx_raw);
            int lane_dword = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16;
            int g_offset_v = lane_dword
                           + idx * seqlen_k_stride * ELEMENT_BYTES / 4
                           + h_load * k_head_stride * ELEMENT_BYTES / 4;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (h_load * (WARP_K_BYTES / ELEMENT_BYTES)
                 + k_stage_id_of_warp * STAGE_ELEMS
                 + col_part_of_warp * 32 * 16) * ELEMENT_BYTES / 4);
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr_base, lds_offset, base_g_offset_s, g_offset_v);
        }
    };

    // Token-group loop: iterate N_GROUPS groups in reverse (i = N_GROUPS-1 .. 0).
    // s_reg is laid out as [(kBlockN/32)][2]; the two axes map to (col_group_of_32, min_tile).
    // For a 16-token group i, the destination is s_reg[i/2][i%2].
    for (int i = N_GROUPS - 1; i >= 0; i--) {

        // ---- Phase 1a: stage-0 owners (warps 2/3) issue 4 loads → head[0..3].stage_0 (headdim [64..127]).
        if (is_stage0_owner) {
            issue_4_loads(i);
        }

        // Barrier: wait warps 2/3's vmcnt=0 AND CTA-sync so warps 0/1 see stage-0 data landing.
        flash::wait_buffer_data_arrived<true>(0);

        // ---- Phase 1b: stage-1 owners (warps 0/1) kick off 4 loads → head[0..3].stage_1 (headdim [0..63]).
        //      Their loads fly in background during MMA stage 0 that follows.
        if (!is_stage0_owner) {
            issue_4_loads(i);
        }

        // ---- Phase 2a: MMA stage 0 (headdim [64..127]) while stage-1 loads are in flight.
        {
            int k_stage_id = 0;   // physical stage 0 = headdim [64..127]
            int k_lds_load_offset = k_lds_base + warp_id * WARP_K_BYTES + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }
        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[2].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[3].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }

        // ---- Phase 2b: wait stage-1 loads (vmcnt=0 + CTA-sync), then MMA stage 1.
        flash::wait_buffer_data_arrived<true>(0);
        {
            int k_stage_id = 1;   // physical stage 1 = headdim [0..63]
            int k_lds_load_offset = k_lds_base + warp_id * WARP_K_BYTES + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }
        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[0].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
    }

    // Mask padding (-1) to -inf here so NeedIndexGuard need not be forced on
    // when seqlen_k >= topk. Load already used max(index,0); mask keeps token 0
    // from participating as a padding stand-in.
    {
        int* index_warp = index_lds_base + warp_id * INDEX_H_STRIDE;
        const int col_idx_offset = n_loop * kBlockN + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < (kBlockN / 32); ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = col_idx_base + vec_idx;
                    if (index_warp[col_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<bool NeedIndexGuard, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_h4bt_n32_ss_topk2048_fast(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr_base,
        Element* v_faker,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_lds_base,
        int batch_stride_k,
        int batch_stride_v,
        int n_loop,
        int k_head_stride,
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    static_assert (kBlockK == 64,  "MSA128 h4bt n32_ss QK: kBlockK must be 64 (half headdim)");
    static_assert (WARP_M == 16,   "MSA128 h4bt n32_ss QK: only WARP_M = 16 is supported");
    static_assert (kHeadDim == 128,"MSA128 h4bt n32_ss QK: only kHeadDim = 128 is supported");
    static_assert (kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_ss QK: only kBlockN in {64,128}");
    // One group covers 32 KV tokens -> s_reg[g][0] and s_reg[g][1].
    constexpr int N_GROUPS = kBlockN / 32;
    static_assert (N_GROUPS == 2 || N_GROUPS == 4, "MSA128 h4bt n32_ss QK: N_GROUPS must be 2 or 4");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int PANEL_ELEMS = 16 * 64;                 // one 16x64 panel (N x headdim-half)
    constexpr int PANEL_BYTES = PANEL_ELEMS * ELEMENT_BYTES;
    constexpr int SLOT_ELEMS = 32 * 64;                  // two panels = 64x32 half
    constexpr int SLOT_BYTES = SLOT_ELEMS * ELEMENT_BYTES;
    constexpr int INDEX_H_STRIDE = 256;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);
    int* index_warp = index_lds_base + warp_id * INDEX_H_STRIDE;

    // half_id 0: headdim[0:64]  (upper); half_id 1: headdim[64:128] (lower).
    // Four corners of the 64x32 half, all written into this warp's own slot:
    //   n_part 0/1 = N[0:16]/[16:32], h_part 0/1 = two 32-dim strips inside the 64.
    auto issue_own_half = [&](int i_group, int half_id) {
        #pragma unroll
        for (int n_part = 0; n_part < 2; ++n_part) {
            int idx_raw = index_warp[(n_loop * kBlockN) + i_group * 32 + n_part * 16 + (tid / 4)];
            int idx = flash::msa128_nonneg_index(idx_raw);
            int lane_dword = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16;
            int g_offset_v = lane_dword
                           + idx * seqlen_k_stride * ELEMENT_BYTES / 4
                           + k_head_stride * ELEMENT_BYTES / 4;
            #pragma unroll
            for (int h_part = 0; h_part < 2; ++h_part) {
                int g_offset_s = half_id * 32 + h_part * 16;
                int lds_offset = __builtin_amdgcn_readfirstlane(
                    (warp_id * SLOT_ELEMS
                     + n_part * PANEL_ELEMS
                     + h_part * 32 * 16) * ELEMENT_BYTES / 4);
                inline_buffer_load_dwordx4_lds(k_lds, k_ptr_base, lds_offset, g_offset_s, g_offset_v);
            }
        }
    };

    auto mma_half = [&](int i_group, int q_base /*0 for upper, 2 for lower*/) {
        #pragma unroll
        for (int n_part = 0; n_part < 2; ++n_part) {
            int k_lds_load_offset = k_lds_base + warp_id * SLOT_BYTES + n_part * PANEL_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
            flash::wait_lds_data_arrived<false>(1);
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i_group][n_part].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[q_base].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i_group][n_part].f32);
            }
            flash::wait_lds_data_arrived<false>(0);
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i_group][n_part].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[q_base + 1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i_group][n_part].f32);
            }
        }
    };

    for (int i = N_GROUPS - 1; i >= 0; i--) {
        // Upper headdim half [0:64] for all 4 tokens -> wait -> MMA with q_reg[0,1].
        issue_own_half(i, /*half_id=*/0);
        flash::wait_buffer_data_arrived<true>(0);
        mma_half(i, /*q_base=*/0);

        // Lower headdim half [64:128] overwrites the same 16KB -> wait -> MMA with q_reg[2,3].
        issue_own_half(i, /*half_id=*/1);
        flash::wait_buffer_data_arrived<true>(0);
        mma_half(i, /*q_base=*/2);
    }

    {
        const int col_idx_offset = n_loop * kBlockN + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < (kBlockN / 32); ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = col_idx_base + vec_idx;
                    if (index_warp[col_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<bool NeedIndexGuard, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_h4bt_topk2048_fast(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr_base,
        Element* v_faker,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_lds_base,
        int batch_stride_k,
        int batch_stride_v,
        int n_loop,
        int k_head_stride,
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    // kBlockK=64：一拍 64×16 的 headdim（q_reg[0,1]/[2,3]），不是 kernel traits 的 32。
    static_assert (kBlockK == 64,  "MSA128 h4bt QK: kBlockK is the 64-dim of a 64x16 tile");
    static_assert (WARP_M == 16,   "MSA128 h4bt QK: only WARP_M = 16 is supported");
    static_assert (WARP_N == 16,   "MSA128 h4bt QK: WARP_N is 16 (one 16-token group)");
    static_assert (kHeadDim == 128,"MSA128 h4bt QK: only kHeadDim = 128 is supported");
    static_assert (kBlockN == 64 || kBlockN == 128, "MSA128 h4bt QK: only kBlockN in {64,128} is supported");
    constexpr int N_GROUPS = kBlockN / WARP_N;
    static_assert (N_GROUPS == 4 || N_GROUPS == 8, "MSA128 h4bt QK: N_GROUPS must be 4 or 8");
    constexpr int N_TILES = N_GROUPS * 2;

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int BLOCK_ELEMS = 16 * 64;          // 一块 64×16
    constexpr int STAGE_ELEMS = BLOCK_ELEMS * 4;  // 一拍 4 块
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int BLOCK_BYTES = BLOCK_ELEMS * ELEMENT_BYTES;
    constexpr int INDEX_H_STRIDE = 256;
    // 每 warp 每拍 4 笔 dwordx4：4 块 K × 本 warp 的 1 条 32-col。
    // ping-pong：wait(4) = 刚发出的 4 笔还在飞，上一拍 4 笔已进 LDS。
    constexpr int K_LOAD_REQUESTS = 4;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);
    const int col_part = warp_id & 1;
    const int lane_dword = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16;

    // Ping-pong stage：0 = 当前 MMA 的 4×16×64，1 = 下一拍正在飞的 4×16×64。
    int k_stage_id = 0;

    // ---- prologue：发 tile 0（G0 前 64）进 stage 0。4 条 wave 都发，无 owner-if。
    {
        constexpr int t = 0;
        const int i_group = t / 2;
        const int g_offset_s = col_part * 16;
        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int block = 0; block < 4; ++block) {
            int* index_ptr_h = index_lds_base + block * INDEX_H_STRIDE;
            int idx_raw = index_ptr_h[(n_loop * kBlockN) + i_group * 16 + (tid / 4)];
            int idx = flash::msa128_nonneg_index(idx_raw);
            int g_offset_v = lane_dword
                           + idx * seqlen_k_stride * ELEMENT_BYTES / 4
                           + block * k_head_stride * ELEMENT_BYTES / 4;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (k_stage_id * STAGE_ELEMS
                 + block * BLOCK_ELEMS
                 + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr_base, lds_offset, g_offset_s, g_offset_v);
        }
    }

    #pragma unroll 1
    for (int t = 0; t < N_TILES - 1; ++t) {
        k_stage_id ^= 1;
        const int i_group_next = (t + 1) / 2;
        const int g_offset_s_next = (((t + 1) & 1) ? 32 : 0) + col_part * 16;
        #pragma unroll
        for (int block = 0; block < 4; ++block) {
            int* index_ptr_h = index_lds_base + block * INDEX_H_STRIDE;
            int idx_raw = index_ptr_h[(n_loop * kBlockN) + i_group_next * 16 + (tid / 4)];
            int idx = flash::msa128_nonneg_index(idx_raw);
            int g_offset_v = lane_dword
                           + idx * seqlen_k_stride * ELEMENT_BYTES / 4
                           + block * k_head_stride * ELEMENT_BYTES / 4;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (k_stage_id * STAGE_ELEMS
                 + block * BLOCK_ELEMS
                 + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr_base, lds_offset, g_offset_s_next, g_offset_v);
        }

        // 上一拍 4 笔已落地；本拍 4 笔还在飞。
        flash::wait_buffer_data_arrived<true>(K_LOAD_REQUESTS);

        k_stage_id ^= 1;
        const int i_group = t / 2;
        const int q_base = (t & 1) * 2;
        {
            int k_lds_load_offset = k_lds_base + k_stage_id * STAGE_BYTES + warp_id * BLOCK_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i_group / 2][i_group % 2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[q_base].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i_group / 2][i_group % 2].f32);
            }
        }
        // flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i_group / 2][i_group % 2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[q_base + 1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i_group / 2][i_group % 2].f32);
            }
        }
        k_stage_id ^= 1;
    }

    // ---- drain：收完最后 4 笔，MMA 最后一拍。
    flash::wait_buffer_data_arrived<true>(0);
    {
        constexpr int t = N_TILES - 1;
        const int i_group = t / 2;
        const int q_base = (t & 1) * 2;
        {
            int k_lds_load_offset = k_lds_base + k_stage_id * STAGE_BYTES + warp_id * BLOCK_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i_group / 2][i_group % 2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[q_base].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i_group / 2][i_group % 2].f32);
            }
        }
        // flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i_group / 2][i_group % 2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[q_base + 1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i_group / 2][i_group % 2].f32);
            }
        }
    }

    {
        int* index_warp = index_lds_base + warp_id * INDEX_H_STRIDE;
        const int col_idx_offset = n_loop * kBlockN + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < (kBlockN / 32); ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = col_idx_base + vec_idx;
                    if (index_warp[col_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<bool DecodeCLoad, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_decode_nopage_64_new_888(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr,
        Element* k_ptr_raw,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride_k,
        int batch_stride_v,
        int page_block_size,
        int n_loop,
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    static_assert (kBlockK == 64,  "MSA128 decode QK: kBlockK must be 64");
    static_assert (WARP_M == 16,   "MSA128 decode QK: only WARP_M = 16 is supported");
    static_assert (WARP_N == 64,   "MSA128 decode QK: only WARP_N = 64 is supported");
    static_assert (kHeadDim == 128,"MSA128 decode QK: only kHeadDim = 128 is supported");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int STAGE_ELEMS = 16 * 64;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int K_LOAD_REQUESTS = 1;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    int index_raw[4];
    index_raw[0] = index_ptr[(n_loop * 64) + 0 * 16 + (tid / 4)];
    index_raw[1] = index_ptr[(n_loop * 64) + 1 * 16 + (tid / 4)];
    index_raw[2] = index_ptr[(n_loop * 64) + 2 * 16 + (tid / 4)];
    index_raw[3] = index_ptr[(n_loop * 64) + 3 * 16 + (tid / 4)];

    bool invalid_topk[4];
    invalid_topk[0] = index_raw[0] < 0;
    invalid_topk[1] = index_raw[1] < 0;
    invalid_topk[2] = index_raw[2] < 0;
    invalid_topk[3] = index_raw[3] < 0;

    int index_topk[4];
    index_topk[0] = flash::msa128_nonneg_index(index_raw[0]);
    index_topk[1] = flash::msa128_nonneg_index(index_raw[1]);
    index_topk[2] = flash::msa128_nonneg_index(index_raw[2]);
    index_topk[3] = flash::msa128_nonneg_index(index_raw[3]);

    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);
    using uint4_t = unsigned int __attribute__((ext_vector_type(4)));
    const uint4_t zero4 = {0u, 0u, 0u, 0u};

    for (int i = 3; i >= 0; i--) {
        int k_stage_id = 0;
        const int lane_dword = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16;

        // Prologue: load K[64:128] into stage 0（777 先 load 最后一段）
        {
            int index_block = index_topk[i] / page_block_size;
            int index_offset = index_topk[i] - index_block * page_block_size;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (k_stage_id * STAGE_ELEMS + warp_id * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 32 + warp_id * 16;
            flash::wait_all_warp_arrived();
            if constexpr (DecodeCLoad) {
                const int64_t token_base_elem = int64_t(index_block) * batch_stride_k + int64_t(index_offset) * seqlen_k_stride;
                const int64_t src_elem = token_base_elem + int64_t(g_offset_s + lane_dword) * 4 / ELEMENT_BYTES;
                const int64_t dst_elem = int64_t(lds_offset) * 4 / ELEMENT_BYTES + int64_t(tid) * 16 / ELEMENT_BYTES;
                if (warp_id < 2) {
                    *reinterpret_cast<uint4_t*>(k_lds + dst_elem) = invalid_topk[i] ? zero4 : *reinterpret_cast<const uint4_t*>(k_ptr_raw + src_elem);
                }
            } else {
                if (warp_id < 2) {
                    inline_buffer_load_dwordx4_idxen_lds(k_lds, k_ptr, lds_offset, index_topk[i], g_offset_s, lane_dword);
                }
            }
        }

        if constexpr (STAGES == 2) {
            k_stage_id ^= 1;
        }

        // Issue K[0:64] into the other stage
        {
            int index_block = index_topk[i] / page_block_size;
            int index_offset = index_topk[i] - index_block * page_block_size;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (k_stage_id * STAGE_ELEMS + warp_id * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 0 + warp_id * 16;
            flash::wait_all_warp_arrived();
            if constexpr (DecodeCLoad) {
                const int64_t token_base_elem = int64_t(index_block) * batch_stride_k + int64_t(index_offset) * seqlen_k_stride;
                const int64_t src_elem = token_base_elem + int64_t(g_offset_s + lane_dword) * 4 / ELEMENT_BYTES;
                const int64_t dst_elem = int64_t(lds_offset) * 4 / ELEMENT_BYTES + int64_t(tid) * 16 / ELEMENT_BYTES;
                if (warp_id < 2) {
                    *reinterpret_cast<uint4_t*>(k_lds + dst_elem) = invalid_topk[i] ? zero4 : *reinterpret_cast<const uint4_t*>(k_ptr_raw + src_elem);
                }
            } else {
                if (warp_id < 2) {
                    inline_buffer_load_dwordx4_idxen_lds(k_lds, k_ptr, lds_offset, index_topk[i], g_offset_s, lane_dword);
                }
            }
        }

        if constexpr (DecodeCLoad) {
            flash::wait_all_warp_arrived();
        } else {
            flash::wait_buffer_data_arrived<true>(K_LOAD_REQUESTS);
        }

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[2].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[3].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }

        if constexpr (DecodeCLoad) {
            flash::wait_all_warp_arrived();
        } else {
            flash::wait_buffer_data_arrived<true>(0);
        }

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[0].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
    }

    {
        const int col_idx_offset = n_loop * 64 + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    if (index_ptr[col_idx_base + vec_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<bool DecodeCLoad, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_decode_h4_nopage_64_new_888(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr,
        Element* k_ptr_raw,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride_k,
        int batch_stride_v,
        int page_block_size,
        int n_loop,
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    static_assert (kBlockK == 64,  "MSA128 decode h4 QK: kBlockK must be 64");
    static_assert (WARP_M == 16,   "MSA128 decode h4 QK: only WARP_M = 16 is supported");
    static_assert (WARP_N == 64,   "MSA128 decode h4 QK: only WARP_N = 64 is supported");
    static_assert (kHeadDim == 128,"MSA128 decode h4 QK: only kHeadDim = 128 is supported");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int STAGE_ELEMS = 16 * 64;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_K_BYTES = 2 * STAGE_BYTES;
    constexpr int K_LOAD_REQUESTS = 2;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    int index_topk[4];
    index_topk[0] = index_ptr[(n_loop * 64) + 0 * 16 + (tid / 4)];
    index_topk[1] = index_ptr[(n_loop * 64) + 1 * 16 + (tid / 4)];
    index_topk[2] = index_ptr[(n_loop * 64) + 2 * 16 + (tid / 4)];
    index_topk[3] = index_ptr[(n_loop * 64) + 3 * 16 + (tid / 4)];

    index_topk[0] = flash::msa128_nonneg_index(index_topk[0]);
    index_topk[1] = flash::msa128_nonneg_index(index_topk[1]);
    index_topk[2] = flash::msa128_nonneg_index(index_topk[2]);
    index_topk[3] = flash::msa128_nonneg_index(index_topk[3]);

    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);

    for (int i = 3; i >= 0; i--) {
        int g_offset_v = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16
                       + index_topk[i] * seqlen_k_stride * ELEMENT_BYTES / 4;
        int k_stage_id = 0;

        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (warp_id * 2 * STAGE_ELEMS + k_stage_id * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 32 + col_part * 16;
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        if constexpr (STAGES == 2) {
            k_stage_id ^= 1;
        }

        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (warp_id * 2 * STAGE_ELEMS + k_stage_id * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 0 + col_part * 16;
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        flash::wait_buffer_data_arrived<true>(K_LOAD_REQUESTS);

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + warp_id * WARP_K_BYTES + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[2].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[3].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }

        flash::wait_buffer_data_arrived<true>(0);

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + warp_id * WARP_K_BYTES + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[0].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
    }

    {
        const int col_idx_offset = n_loop * 64 + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    if (index_ptr[col_idx_base + vec_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}

template<bool DecodeCLoad, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, bool Is_FlashMLA>
__forceinline__ __device__ void qk_gemm_msa128_decode_h4_nopage_64_new_888_0(
        vec4_uint qv_ptr,
        vec4_uint q_ptr,
        vec4_uint k_ptr,
        Element* k_ptr_raw,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_qv_stride,
        int __seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride_k,
        int batch_stride_v,
        int page_block_size,
        int n_loop,
        int max_seq_q_offset=0,
        int max_seq_k_offset=0) {

    static_assert (kBlockK == 64,  "MSA128 decode h4 QK: kBlockK must be 64");
    static_assert (WARP_M == 16,   "MSA128 decode h4 QK: only WARP_M = 16 is supported");
    static_assert (WARP_N == 64,   "MSA128 decode h4 QK: only WARP_N = 64 is supported");
    static_assert (kHeadDim == 128,"MSA128 decode h4 QK: only kHeadDim = 128 is supported");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int STAGE_ELEMS = 16 * 64;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_K_BYTES = 2 * STAGE_BYTES;
    constexpr int K_LOAD_REQUESTS = 2;

    __builtin_amdgcn_sched_barrier(0);
    for (int ii = 0; ii < (WARP_M / 16) * (kBlockN / 32); ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    int tid = threadIdx.x % 64;
    int index_topk[4];
    index_topk[0] = index_ptr[(n_loop * 64) + 0 * 16 + (tid / 4)];
    index_topk[1] = index_ptr[(n_loop * 64) + 1 * 16 + (tid / 4)];
    index_topk[2] = index_ptr[(n_loop * 64) + 2 * 16 + (tid / 4)];
    index_topk[3] = index_ptr[(n_loop * 64) + 3 * 16 + (tid / 4)];

    index_topk[0] = flash::msa128_nonneg_index(index_topk[0]);
    index_topk[1] = flash::msa128_nonneg_index(index_topk[1]);
    index_topk[2] = flash::msa128_nonneg_index(index_topk[2]);
    index_topk[3] = flash::msa128_nonneg_index(index_topk[3]);

    union_vec4_f16x2<Element> k_reg[2];
    int k_lds_base = reinterpret_cast<size_t>(k_lds);

    for (int i = 3; i >= 0; i--) {
        int g_offset_v = ((4 - (tid / 8) % 4) * 4 + tid % 4 * 4) % 16
                       + index_topk[i] * seqlen_k_stride * ELEMENT_BYTES / 4;
        int k_stage_id = 0;

        // flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (warp_id * 2 * STAGE_ELEMS + k_stage_id * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 32 + col_part * 16;
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        if constexpr (STAGES == 2) {
            k_stage_id ^= 1;
        }

        // flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (warp_id * 2 * STAGE_ELEMS + k_stage_id * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            int g_offset_s = 0 + col_part * 16;
            inline_buffer_load_dwordx4_lds(k_lds, k_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        flash::wait_buffer_data_arrived<false>(K_LOAD_REQUESTS);

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + warp_id * WARP_K_BYTES + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[2].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[3].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }

        flash::wait_buffer_data_arrived<false>(0);

        k_stage_id ^= 1;
        {
            int k_lds_load_offset = k_lds_base + warp_id * WARP_K_BYTES + k_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(k_lds_load_offset, k_reg[0].f16, k_reg[1].f16, true);
        }

        flash::wait_lds_data_arrived<false>(1);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[0].f16x4[min_tile_k],
                    k_reg[0].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[i/2][i%2].f32 = mmac_4interleave<Element, ElementAccum>(
                    q_reg[1].f16x4[min_tile_k],
                    k_reg[1].f16x4[min_tile_k],
                    s_reg[i/2][i%2].f32);
            }
        }
    }

    {
        const int col_idx_offset = n_loop * 64 + (tid >> 4) * 4;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    if (index_ptr[col_idx_base + vec_idx] < 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}
