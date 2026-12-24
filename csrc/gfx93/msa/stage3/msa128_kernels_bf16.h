#pragma once

// MSA 128/128 BF16 attention kernels (prefill + decode, 64:1 and 64:4).
//
// These are copies of the DSA topk2048 fast / decode kernels adapted to
// d_qk = d_v = 128. They live in namespace flash because they reuse the
// softmax / epilogue / scheduler helpers from flash_fwd_b16_mla.h, which is
// included read-only: nothing in the DSA file is modified or overridden.

#include "gfx93/prefill/sparse/dsa_mls/legacy/src/flash_fwd_b16_mla.h"

#include "gfx93/msa/stage3/msa128_qk_gemm.h"
#include "gfx93/msa/stage3/msa128_pv_gemm.h"

namespace flash {

template<bool Indexed, typename Element>
__device__ __forceinline__ vec4_uint msa128_kv_descriptor(Element* ptr, int stride, int rows) {
    if constexpr (Indexed) return prepare_for_buffer_load_with_stride_bound(ptr, stride, rows);
    return tcp_cache_swizzle_func<64, Element>(ptr);
}


template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, typename Params>
__global__ void __launch_bounds__(256, 1) flash_fwd_mla_decode_kernel_gfx938_msa_prefill_topk2048_fast_nopage_64(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    using index_t           = typename Kernel_traits::index_t;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps   = Kernel_traits::kNWarps;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;
    constexpr int WARP_NUM  = kBlockM / WARP_M;

    {
        const int bidh = blockIdx.y;
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;

        // Is_FlashMLA为true则无qv，为False则有qv，适配FA3和FlashMLA接口
        constexpr bool Is_FlashMLA = !Is_prefix;

        // 获取当前任务的长度
        int sum_s_q = Is_FlashMLA ? 0: params.max_seqlen;
        int actual_seqlen_q = params.seqlen_q;
        int actual_seqlen_k = 2048;

        // 处理边界
        if (m_block * kBlockM >= actual_seqlen_q) return;
        const int warp_offset_in_seq_q = m_block * kBlockM + warp_id * WARP_M;
        const int warp_seqq_limit      = Is_even_MN ? 0: actual_seqlen_q - m_block * kBlockM;

        // 分配 lds Q/P same place, K/V same place;
        // extern __shared__ Element smem[];
        // int* index_lds = (int *)&(smem);
        // Element* q_lds = (Element*)(index_lds + 1024 + 256);         // 16KB
        // Element* k_lds = q_lds + ((8*1024) / sizeof(Element)); // 16KB
        // Element* v_lds = q_lds;                                 // 32KB
        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);                     // 16KB
        Element* k_lds = q_lds; // 16KB
        Element* v_lds = q_lds;  
        int* index_lds = (int *)(q_lds + 8 * 1024);
        // int* sIndices = (int *)(q_lds + 8192); 
        // 计算当前任务沿着 seqlenKV 方向的 block 起始位置和终止位置
        const int linear_q_start = m_block * kBlockM;
        const int query_idx = linear_q_start / params.ngroups;
        const int q_head_start = linear_q_start - query_idx * params.ngroups;
        constexpr int real_topk = 2048;
        const int n_block_min = 0;
        int n_block_max = real_topk / kBlockN;

        // 计算数据跨度
        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;
        int seqlen_qv_stride = params.qv_row_stride;    // 当走FlashMLA接口时，不会使用

        int row_offset_q, row_offset_k, row_offset_v, row_offset_o, row_offset_lse, row_offset_qv;
        int headdim_split_id = 0;

        // const int page_block_size = params.page_block_size;
        // int *block_table = params.block_table + bidb * params.block_table_batch_stride;
        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + (q_head_start / params.ngroups) * params.sparse_indices_head_stride;
        // const int block_table_idx = 0;
        // const int block_table_offset = 0;

        row_offset_q   = bidb * int64_t(params.q_batch_stride) + query_idx * int64_t(params.q_token_stride) + q_head_start * int64_t(params.q_head_stride);
        row_offset_k   = 0;
        row_offset_v   = 0;
        row_offset_o   = bidb * int64_t(params.o_batch_stride) + query_idx * int64_t(params.o_row_stride) + q_head_start * int64_t(params.o_head_stride);
        row_offset_lse = bidb * params.seqlen_q + m_block * kBlockM;
        // row_offset_k = bidb * int64_t(params.k_batch_stride) + block_table_offset * params.k_row_stride + (bidh / params.h_h_k_ratio) * params.k_head_stride;
        // row_offset_v = bidb * int64_t(params.v_batch_stride) + block_table_offset * params.v_row_stride + (bidh / params.h_h_k_ratio) * params.v_head_stride;

        // 根据起始数据偏移量准备 Q/K/V 的 buffer resource 寄存器
        // q_ptr : 64 | qv_ptr : 512 | k_ptr : 64(k_rope) | v_ptr : 512(k_nope)
        vec4_uint qv_ptr;
        auto q_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + row_offset_qv);
        auto k_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // MSA 128: 使用 swizzle<64>（INDEX_STRIDE=64 f16=128B），与 DSA 一致，
        // 使 ds_read_matrix_format/trans_format 能正确读取 LDS 中的矩阵数据
        auto k_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto v_ptr = prepare_for_matrix_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        // MSA 128: V 同样使用 swizzle<64>
        auto v_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto index_ptr_buffer = tcp_cache_swizzle_func<0, int>(reinterpret_cast<int*>(index_ptr));
        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;
        auto v_faker = reinterpret_cast<Element*>(params.v_ptr) + row_offset_v;
        // apply causal mask 的步骤和 no causal mask 的步骤分开算
        constexpr int n_masking_steps = 1;

        int tid = threadIdx.x % 64;
        int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 4 * 64);
        int g_offset_v = tid * 4;
        int g_offset_s = warp_id * 256;
        inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v); 
        if constexpr (NeedIndexGuard) {
            flash::wait_buffer_data_arrived<true>(0);
            int index_offset = warp_id * 256 + tid * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_index = index_offset + i;
                int index_value = index_lds[local_index];
                index_lds[local_index] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
            }
            flash::wait_all_warp_arrived();
        }

        // 是否做 prefetch K, PV 结束后, prefetch K 有风险
        constexpr bool PREFETCH_K = (Is_even_MN) and( ( kHeadDim == 576 and kHeadDimV == 512 )); // 简单场景下开启
        constexpr bool ALLOW_PREFETCH = (STAGES > 1); // 客观上决定是否开启 prefetch
        if constexpr (PREFETCH_K and ALLOW_PREFETCH) {
            if (n_block_min < n_block_max - n_masking_steps) {
                prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, kBlockK, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, Is_even_MN ? 0: actual_seqlen_q - m_block * kBlockM);
                prefetch_k_to_lds_mls_ds_576_512<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN>(k_ptr, k_lds, warp_id, seqlen_k_stride, Is_even_MN ? 0: actual_seqlen_k - n_block_min * kBlockN);
            }
        }

        vec_Accum<ElementAccum> scores_max[WARP_M / 16]; // 只处理16行,所以只有1个reg
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];

        // 内联失败，手动展开
        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            constexpr int M_MMAC_COUNT = 1;

            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }

            uint64_t pk_zero = 0;
            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        // #if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
                        // acc_o[i][min_tile_n].u64[0] = __builtin_hcu_mov_b64(pk_zero);
                        // acc_o[i][min_tile_n].u64[1] = __builtin_hcu_mov_b64(pk_zero);
                        // #else
                        acc_o[i][min_tile_n].f32[0] = 0;
                        acc_o[i][min_tile_n].f32[1] = 0;
                        acc_o[i][min_tile_n].f32[2] = 0;
                        acc_o[i][min_tile_n].f32[3] = 0;
                        // #endif
                    }
                }
            }
        }

        // MSA 128: q_reg 每 K-pass 需要 2 个槽，共 kHeadDim/kBlockK=2 pass → 4 个槽
        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];

        auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;

        prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);

        QK_GEMM_FUNC_new(q_ptr /* q128 */, q_ptr /* q128 */, k_ptr_buffer /* k128 */, v_ptr_buffer /* v128 */, q_lds, k_lds, v_lds, q_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);

        // MSA 128: 使用专用 128 headdim QK GEMM，避免硬编码 q_reg[16]/[17] 的 OOB 问题
        auto QK_GEMM_FUNC = &qk_gemm_msa128_nopage_64_new_777_topk2048_fast<NeedIndexGuard, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        auto PV_GEMM_FUNC = &pv_gemm_prefetch_k_mls_ds_576_512<PREFETCH_K, kHeadDim, kHeadDimV, kBlockM, kBlockK, kBlockN, WARP_M, kBlockK, STAGES, Element, ElementAccum, Is_even_MN>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_prefetch_k_mls_ds_128_128_nopage_64_new_999_topk2048_fast<NeedIndexGuard, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN>;
 
        // Mainloop, 主循环, 不做 causal mask 的部分
        for (int n_block_loop = n_block_min; n_block_loop < 16; ++n_block_loop) {
            
            // 计算当前 loop 下 seqlen_kv 的数据起始位置和边界
            int warp_offset_in_seqkv = n_block_loop * kBlockN;
            int warp_seqkv_limit     = Is_even_MN ? 0: actual_seqlen_k - warp_offset_in_seqkv;

            // 预取 K 的数据到 lds // 预取 k_ptr(k_rope), q_ptr 到 k_lds, q_lds
            // if constexpr (not PREFETCH_K) {
            //     // prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, kBlockK, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);
            //     prefetch_k_to_lds_mls_ds_576_512_buffer_load_nopage<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN>(k_ptr_buffer, k_lds, warp_id, seqlen_k_stride, index_lds, params.k_batch_stride, n_block_loop, warp_seqkv_limit);
            // }

            // 准备 QK gemm 输出的寄存器
            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];

            // QK gemm
            if constexpr (Is_FlashMLA) {
                QK_GEMM_FUNC(q_ptr /* q576 */, q_ptr /* q576 */, k_ptr_buffer /* k576 */, v_faker /* v512 */, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.k_batch_stride, params.v_batch_stride, n_block_loop, warp_seqq_limit, warp_seqkv_limit);
            } else {
                // QK_GEMM_FUNC(qv_ptr /* qv512 */, q_ptr /* q64 */, v_ptr /* k512 */, v_ptr /* kv512 */, q_lds, k_lds, v_lds, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, warp_seqq_limit, warp_seqkv_limit);
            }

            // if constexpr (!Is_causal) {
            //     if constexpr (!Is_even_MN) { prefill_mla_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, warp_seqkv_limit); }
            // } else {
            //         if constexpr (Is_MTP) {
            //             if constexpr (Is_FlashMLA) {
            //                 flashmla_apply_mtp_mask_causal_gfx938<vec4_Accum<ElementAccum>, kBlockN, WARP_M, WARP_NUM>(s_reg, warp_offset_in_seqkv/* n_block_loop * kBlockN */, actual_seqlen_k, warp_offset_in_seq_q/* m_block * kBlockM + warp_id_row * 16 */, actual_seqlen_q, params.ngroups, params.mtp);
            //             } else {
            //                 prefill_mla_apply_mtp_mask_causal_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, warp_offset_in_seqkv, actual_seqlen_k, warp_offset_in_seq_q, actual_seqlen_q);
            //             }
            //         } else {
            //             prefill_mla_apply_mask_causal_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, warp_offset_in_seqkv, actual_seqlen_k, warp_offset_in_seq_q, actual_seqlen_q);
            //         }
            // }

            if constexpr (NeedIndexGuard) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, index_lds, warp_offset_in_seqkv, real_topk);
            }

            // 对 QK 输出做 softmax, 以及重放缩 acc_o/scores_sum
            prefill_mla_softmax_rescale_o<false, Is_causal, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            // softmax(QK) f32 -> f16
            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1/* M_MMAC_COUNT */>(p_reg, s_reg);

            // PV gemm
            PV_GEMM_FUNC_IN_MASK(k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.v_batch_stride, n_block_loop, warp_seqq_limit, warp_seqkv_limit);

            // int abc[1];
            // int index_topk = index_ptr[(n_block_loop * 64) + warp_id * 16];
            // int offset_m = index_topk * seqlen_k_stride;
            // auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m)); 
            // inline_s_load_dword(abc[0], g_abc, 0); 

        }

        lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 4 * 64);
        g_offset_v = tid * 4;
        g_offset_s = 1024 + warp_id * 256;
        inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v); 
        flash::wait_buffer_data_arrived<true>(0);
        if constexpr (NeedIndexGuard) {
            int index_offset = warp_id * 256 + tid * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_index = index_offset + i;
                int index_value = index_lds[local_index];
                index_lds[local_index] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
            }
            flash::wait_all_warp_arrived();
        }

        for (int n_block_loop = 16; n_block_loop < n_block_max; ++n_block_loop) {

            // 计算当前 loop 下 seqlen_kv 的数据起始位置和边界
            int warp_offset_in_seqkv = n_block_loop * kBlockN;
            int warp_seqkv_limit     = Is_even_MN ? 0: actual_seqlen_k - warp_offset_in_seqkv;
            int n_loop_real = n_block_loop - 16;
            // 预取 K 的数据到 lds // 预取 k_ptr(k_rope), q_ptr 到 k_lds, q_lds
            // if constexpr (not PREFETCH_K) {
            //     // prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, kBlockK, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);
            //     prefetch_k_to_lds_mls_ds_576_512_buffer_load_nopage<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN>(k_ptr_buffer, k_lds, warp_id, seqlen_k_stride, index_lds, params.k_batch_stride, n_loop_real, warp_seqkv_limit);
            // }

            // 准备 QK gemm 输出的寄存器
            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];

            // QK gemm
            if constexpr (Is_FlashMLA) {
                QK_GEMM_FUNC(q_ptr /* q576 */, q_ptr /* q576 */, k_ptr_buffer /* k576 */, v_faker /* v512 */, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.k_batch_stride, params.v_batch_stride, n_loop_real, warp_seqq_limit, warp_seqkv_limit);
            } else {
                // QK_GEMM_FUNC(qv_ptr /* qv512 */, q_ptr /* q64 */, v_ptr /* k512 */, v_ptr /* kv512 */, q_lds, k_lds, v_lds, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, warp_seqq_limit, warp_seqkv_limit);
            }

            // if constexpr (!Is_causal) {
            //     if constexpr (!Is_even_MN) { prefill_mla_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, warp_seqkv_limit); }
            // } else {
            //         if constexpr (Is_MTP) {
            //             if constexpr (Is_FlashMLA) {
            //                 flashmla_apply_mtp_mask_causal_gfx938<vec4_Accum<ElementAccum>, kBlockN, WARP_M, WARP_NUM>(s_reg, warp_offset_in_seqkv/* n_block_loop * kBlockN */, actual_seqlen_k, warp_offset_in_seq_q/* m_block * kBlockM + warp_id_row * 16 */, actual_seqlen_q, params.ngroups, params.mtp);
            //             } else {
            //                 prefill_mla_apply_mtp_mask_causal_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, warp_offset_in_seqkv, actual_seqlen_k, warp_offset_in_seq_q, actual_seqlen_q);
            //             }
            //         } else {
            //             prefill_mla_apply_mask_causal_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, warp_offset_in_seqkv, actual_seqlen_k, warp_offset_in_seq_q, actual_seqlen_q);
            //         }
            // }

            if constexpr (NeedIndexGuard) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, index_lds, warp_offset_in_seqkv, real_topk);
            }

            // 对 QK 输出做 softmax, 以及重放缩 acc_o/scores_sum
            prefill_mla_softmax_rescale_o<false, Is_causal, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1/* M_MMAC_COUNT */>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            // softmax(QK) f32 -> f16
            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1/* M_MMAC_COUNT */>(p_reg, s_reg);

            // PV gemm
            PV_GEMM_FUNC_IN_MASK(k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.v_batch_stride, n_loop_real, warp_seqq_limit, warp_seqkv_limit);

            // int abc[1];
            // int32_t offset_m = (((n_block_loop + 1) % 32) * 64) + warp_id * 16 + (tid / 4); 
            // auto g_abc = __builtin_amdgcn_readfirstlane(reinterpret_cast<uint64_t>(index_ptr + offset_m)); 
            // inline_s_load_dword(abc[0], g_abc, 0); 

        }
        /**********************************************************************************************************************************/
        // Epilogue: rescale acco
        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1/* M_MMAC_COUNT */>(acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0/* params.rp_dropout */);
        /**************************************************************************************************************************************/
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;
        if (params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, Is_even_MN, false/*SplitD*/, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1/* M_MMAC_COUNT */>(lse, params.softmax_lse_ptr, row_offset_lse, warp_id, lane_id, 0, actual_seqlen_q - m_block * kBlockM);
        }
        /**************************************************************************************************************************************/
        Element* o_ptr = reinterpret_cast<Element *>(params.o_ptr) + row_offset_o;
        prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN, Is_Interleave, false/*TcpSwizzle*/, Element, ElementAccum, 1/* M_MMAC_COUNT */>(o_ptr, acc_o, m_block, warp_id, lane_id, seqlen_o_stride, actual_seqlen_q);
    }
#endif
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, bool DecodeCLoad, typename Params>
__global__ void __launch_bounds__(256, 1) flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    using index_t           = typename Kernel_traits::index_t;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps   = Kernel_traits::kNWarps;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;
    constexpr int WARP_NUM  = kBlockM / WARP_M;

    {
        const int bidh = blockIdx.y;
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;

        constexpr bool Is_FlashMLA = !Is_prefix;

        int actual_seqlen_q = params.seqlen_q;
        int actual_seqlen_k = 2048;

        if (m_block * kBlockM >= actual_seqlen_q) return;
        const int warp_offset_in_seq_q = m_block * kBlockM + warp_id * WARP_M;
        const int warp_seqq_limit      = Is_even_MN ? 0: actual_seqlen_q - m_block * kBlockM;

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        int* index_lds = (int *)(q_lds + 8 * 1024);

        const int linear_q_start = m_block * kBlockM;
        const int query_idx = linear_q_start / params.ngroups;
        const int q_head_start = linear_q_start - query_idx * params.ngroups;
        const int actual_block_m = min(kBlockM, params.ngroups - q_head_start);
        constexpr int real_topk = 2048;
        const int n_block_min = 0;
        int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;
        int seqlen_qv_stride = params.qv_row_stride;

        int row_offset_q, row_offset_k, row_offset_v, row_offset_o, row_offset_lse, row_offset_qv;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + (q_head_start / params.ngroups) * params.sparse_indices_head_stride;

        row_offset_q   = bidb * int64_t(params.q_batch_stride) + query_idx * int64_t(params.q_token_stride) + q_head_start * int64_t(params.q_head_stride);
        row_offset_k   = 0;
        row_offset_v   = 0;
        row_offset_o   = bidb * int64_t(params.o_batch_stride) + query_idx * int64_t(params.o_row_stride) + q_head_start * int64_t(params.o_head_stride);
        row_offset_lse = bidb * params.seqlen_q + m_block * kBlockM;

        vec4_uint qv_ptr;
        auto q_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + row_offset_qv);
        auto k_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto k_ptr_buffer = prepare_for_buffer_load_with_stride_bound(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k, params.k_row_stride, params.seqlen_k);
        auto v_ptr = prepare_for_matrix_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto v_ptr_buffer = prepare_for_buffer_load_with_stride_bound(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v, params.v_row_stride, params.seqlen_k);
        auto index_ptr_buffer = tcp_cache_swizzle_func<0, int>(reinterpret_cast<int*>(index_ptr));
        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;
        auto v_faker = reinterpret_cast<Element*>(params.v_ptr) + row_offset_v;

        int tid = threadIdx.x % 64;
        int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 4 * 64);
        int g_offset_v = tid * 4;
        int g_offset_s = warp_id * 256;
        inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
        flash::wait_buffer_data_arrived<true>(0);
        if constexpr (NeedIndexGuard) {
            int index_offset = warp_id * 256 + tid * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_index = index_offset + i;
                int index_value = index_lds[local_index];
                index_lds[local_index] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
            }
            flash::wait_all_warp_arrived();
        }

        constexpr bool PREFETCH_K = false;

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];

        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            constexpr int M_MMAC_COUNT = 1;

            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }

            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        acc_o[i][min_tile_n].f32[0] = 0;
                        acc_o[i][min_tile_n].f32[1] = 0;
                        acc_o[i][min_tile_n].f32[2] = 0;
                        acc_o[i][min_tile_n].f32[3] = 0;
                    }
                }
            }
        }

        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];

        auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;

        prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);

        QK_GEMM_FUNC_new(q_ptr, q_ptr, k_ptr_buffer, v_ptr_buffer, q_lds, k_lds, v_lds, q_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);

        auto QK_GEMM_FUNC = &qk_gemm_msa128_decode_nopage_64_new_888<DecodeCLoad, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_decode_nopage_64_new_999<DecodeCLoad, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN>;

        for (int n_block_loop = n_block_min; n_block_loop < 16; ++n_block_loop) {
            int warp_offset_in_seqkv = n_block_loop * kBlockN;
            int warp_seqkv_limit     = Is_even_MN ? 0: actual_seqlen_k - warp_offset_in_seqkv;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];

            if constexpr (Is_FlashMLA) {
                QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.k_batch_stride, params.v_batch_stride, params.page_block_size, n_block_loop, warp_seqq_limit, warp_seqkv_limit);
            }

            decode_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_lds, warp_offset_in_seqkv, real_topk);

            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(v_faker, k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.v_batch_stride, params.page_block_size, n_block_loop, warp_seqq_limit, warp_seqkv_limit);
        }

        lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 4 * 64);
        g_offset_v = tid * 4;
        flash::wait_all_warp_arrived();
        g_offset_s = 1024 + warp_id * 256;
        inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
        flash::wait_buffer_data_arrived<true>(0);
        if constexpr (NeedIndexGuard) {
            int index_offset = warp_id * 256 + tid * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_index = index_offset + i;
                int index_value = index_lds[local_index];
                index_lds[local_index] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
            }
            flash::wait_all_warp_arrived();
        }

        for (int n_block_loop = 16; n_block_loop < n_block_max; ++n_block_loop) {
            int warp_offset_in_seqkv = n_block_loop * kBlockN;
            int warp_seqkv_limit     = Is_even_MN ? 0: actual_seqlen_k - warp_offset_in_seqkv;
            int n_loop_real = n_block_loop - 16;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];

            if constexpr (Is_FlashMLA) {
                QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.k_batch_stride, params.v_batch_stride, params.page_block_size, n_loop_real, warp_seqq_limit, warp_seqkv_limit);
            }

            decode_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_lds, n_loop_real * kBlockN, 1024);

            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(v_faker, k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.v_batch_stride, params.page_block_size, n_loop_real, warp_seqq_limit, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        decode_dsa_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0,
            params.attn_sink == nullptr ? nullptr : params.attn_sink + q_head_start);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;
        if (params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, Is_even_MN, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(lse, params.softmax_lse_ptr, row_offset_lse, warp_id, lane_id, 0, actual_block_m);
        }
        Element* o_ptr = reinterpret_cast<Element *>(params.o_ptr) + row_offset_o;
        prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN, Is_Interleave, false, Element, ElementAccum, 1>(o_ptr, acc_o, 0, warp_id, lane_id, seqlen_o_stride, actual_block_m);
    }
#endif
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, bool DecodeCLoad, typename Params>
__global__ void __launch_bounds__(256, 1) flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;

    {
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;
        constexpr bool Is_FlashMLA = !Is_prefix;

        int actual_seqlen_q = params.seqlen_q;
        if (m_block * kBlockM >= actual_seqlen_q) return;
        const int warp_seqq_limit = Is_even_MN ? 0 : actual_seqlen_q - m_block * kBlockM;

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        int* index_lds = (int *)(q_lds + 8 * 1024);

        const int query_idx = m_block;
        const int kv_head = warp_id;
        constexpr int real_topk = 2048;
        const int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;
        int seqlen_qv_stride = params.qv_row_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        int row_offset_q = bidb * int64_t(params.q_batch_stride) + query_idx * int64_t(params.q_token_stride);
        int row_offset_o = bidb * int64_t(params.o_batch_stride) + query_idx * int64_t(params.o_row_stride);
        int row_offset_lse = bidb * params.seqlen_q + m_block * kBlockM;
        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        vec4_uint qv_ptr;
        auto q_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        auto k_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto k_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto v_ptr = prepare_for_matrix_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto v_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto index_ptr_buffer = tcp_cache_swizzle_func<0, int>(reinterpret_cast<int*>(index_ptr));
        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;
        auto v_faker = reinterpret_cast<Element*>(params.v_ptr) + row_offset_v;

        int tid = threadIdx.x % 64;

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];
        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }
            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    acc_o[i][min_tile_n].f32[0] = 0;
                    acc_o[i][min_tile_n].f32[1] = 0;
                    acc_o[i][min_tile_n].f32[2] = 0;
                    acc_o[i][min_tile_n].f32[3] = 0;
                }
            }
        }

        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];
        auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);
        QK_GEMM_FUNC_new(q_ptr, q_ptr, k_ptr_buffer, v_ptr_buffer, q_lds, k_lds, v_lds, q_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);

        auto QK_GEMM_FUNC = &qk_gemm_msa128_decode_h4_nopage_64_new_888<DecodeCLoad, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_decode_h4_nopage_64_new_999<DecodeCLoad, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN>;

        for (int n_block_loop = 0; n_block_loop < n_block_max; ++n_block_loop) {
            if ((n_block_loop % 4) == 0) {
                int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 256);
                int g_offset_s = n_block_loop * 64;
                int g_offset_v = tid * 4;
                inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
                flash::wait_buffer_data_arrived<true>(0);
                if constexpr (NeedIndexGuard) {
                    int index_offset = warp_id * 256 + tid * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int index_value = index_lds[index_offset + i];
                        index_lds[index_offset + i] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
                    }
                    flash::wait_all_warp_arrived();
                }
            }

            int n_loop_local = n_block_loop % 4;
            int warp_offset_in_seqkv = n_loop_local * kBlockN;
            int warp_seqkv_limit = Is_even_MN ? 0 : 2048 - n_block_loop * kBlockN;
            int* index_warp = index_lds + warp_id * 256;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_warp, params.k_batch_stride, params.v_batch_stride, params.page_block_size, n_loop_local, warp_seqq_limit, warp_seqkv_limit);

            decode_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_warp, warp_offset_in_seqkv, 256);

            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(v_faker, k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_warp, params.v_batch_stride, params.page_block_size, n_loop_local, warp_seqq_limit, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        decode_dsa_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0, nullptr);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;
        if (params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, Is_even_MN, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(lse, params.softmax_lse_ptr, row_offset_lse, warp_id, lane_id, 0, actual_seqlen_q - m_block * kBlockM);
        }
        Element* o_ptr = reinterpret_cast<Element *>(params.o_ptr) + row_offset_o;
        prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN, Is_Interleave, false, Element, ElementAccum, 1>(o_ptr, acc_o, m_block, warp_id, lane_id, seqlen_o_stride, actual_seqlen_q);
    }
#endif
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, bool DecodeCLoad, typename Params>
__global__ void __launch_bounds__(256, 1) flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4_splitkv(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;

    {
        const int bidb = blockIdx.z;
        const int split_id = blockIdx.y;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x / 2;
        constexpr bool Is_FlashMLA = !Is_prefix;

        int actual_seqlen_q = params.seqlen_q;
        if (m_block * kBlockM >= actual_seqlen_q) return;
        const int warp_seqq_limit = Is_even_MN ? 0 : actual_seqlen_q - m_block * kBlockM;

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        // Q is consumed before the loop. Its upper LDS half can then
        // hold the two index windows, above the 4 KiB K/V slot per wave.
        int* index_lds = reinterpret_cast<int*>(q_lds + 2 * 2048);

        const int query_idx = m_block;
        // Each half of a query owns two consecutive KV heads.
        const int kv_head = (blockIdx.x % 2) * 2 + warp_id;
        constexpr int real_topk = 2048;
        const int n_block_total = real_topk / kBlockN;
        const int tiles_per_split = params.partition_size / kBlockN;
        int n_block_min = split_id * tiles_per_split;
        int n_block_max = n_block_min + tiles_per_split;
        if (n_block_max > n_block_total) n_block_max = n_block_total;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_qv_stride = params.qv_row_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        int64_t row_offset_q = bidb * int64_t(params.q_batch_stride) + query_idx * int64_t(params.q_token_stride)
                         + (kv_head - warp_id) * WARP_M * params.q_head_stride;
        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;
        const int64_t official_split_idx = int64_t(bidb) * params.num_splits + split_id;
        const int64_t official_accum_row_offset = (official_split_idx * params.max_seqlen + query_idx) * kBlockM * kHeadDimV;
        const int64_t official_lse_row_offset = official_split_idx * params.max_seqlen * kBlockM + query_idx * kBlockM;

        vec4_uint qv_ptr;
        auto q_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        auto k_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto k_ptr_buffer = msa128_kv_descriptor<DecodeCLoad>(
            reinterpret_cast<Element*>(params.k_ptr) + row_offset_k, params.k_row_stride, params.seqlen_k);
        auto v_ptr = prepare_for_matrix_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto v_ptr_buffer = msa128_kv_descriptor<DecodeCLoad>(
            reinterpret_cast<Element*>(params.v_ptr) + row_offset_v, params.v_row_stride, params.seqlen_k);
        auto index_ptr_buffer = tcp_cache_swizzle_func<0, int>(reinterpret_cast<int*>(index_ptr));
        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;
        auto v_faker = reinterpret_cast<Element*>(params.v_ptr) + row_offset_v;

        int tid = threadIdx.x % 64;
        constexpr bool Paged = msa128_page_input<Params>;
        using Index = std::conditional_t<Paged, Msa128TileIndices, int*>;
        Msa128Page page{};
        if constexpr (Paged) {
            page = msa128_lookup_page(params, index_ptr, tid, bidb, query_idx);
        }

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];
        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }
            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    acc_o[i][min_tile_n].f32[0] = 0;
                    acc_o[i][min_tile_n].f32[1] = 0;
                    acc_o[i][min_tile_n].f32[2] = 0;
                    acc_o[i][min_tile_n].f32[3] = 0;
                }
            }
        }

        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];
        auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q_1<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        prefetch_q_to_lds_mls_ds_576_512_1<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);
        QK_GEMM_FUNC_new(q_ptr, q_ptr, k_ptr_buffer, v_ptr_buffer, q_lds, k_lds, v_lds, q_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);
        flash::wait_all_warp_arrived();
        auto QK_GEMM_FUNC = &qk_gemm_msa128_decode_h4_nopage_64_new_888_0<DecodeCLoad, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA, Index>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_decode_h4_nopage_64_new_999_1<DecodeCLoad, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN, Index>;
        auto PV_GEMM_PREFETCH_V = &pv_gemm_msa128_decode_prefetch_v<DecodeCLoad, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN, Index>;

        for (int n_block_loop = n_block_min; n_block_loop < n_block_max; ++n_block_loop) {
            Index index_warp;
            int n_loop_local;
            if constexpr (Paged) {
                const auto tile = msa128_page_tile<kBlockN>(page, n_block_loop);
                if (tile.count <= 0) continue;
                const int64_t base = tile.base;
                k_ptr_buffer = tcp_cache_swizzle_func<64, Element>(
                    reinterpret_cast<Element*>(params.k_ptr) + row_offset_k + base * seqlen_k_stride);
                v_ptr_buffer = tcp_cache_swizzle_func<64, Element>(
                    reinterpret_cast<Element*>(params.v_ptr) + row_offset_v + base * seqlen_v_stride);
                index_warp = {tile.count};
                n_loop_local = 0;
            } else {
                if (n_block_loop == n_block_min || (n_block_loop % 4) == 0) {
                    int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 256);
                    int g_offset_s = (n_block_loop / 4) * 4 * 64;  // 会多加载
                    int g_offset_v = tid * 4;
                    inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
                    flash::wait_buffer_data_arrived<false>(0);
                    if constexpr (NeedIndexGuard) {
                        int index_offset = warp_id * 256 + tid * 4;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int index_value = index_lds[index_offset + i];
                            index_lds[index_offset + i] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
                        }
                        flash::wait_all_warp_arrived();
                    }
                }
                n_loop_local = n_block_loop % 4;
                index_warp = index_lds + warp_id * 256;
            }
            int warp_offset_in_seqkv = n_loop_local * kBlockN;
            int warp_seqkv_limit = Is_even_MN ? 0 : 2048 - n_block_loop * kBlockN;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_warp, params.k_batch_stride, params.v_batch_stride, params.page_block_size, n_loop_local, warp_seqq_limit, warp_seqkv_limit);
            
            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            PV_GEMM_PREFETCH_V(v_faker, k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_warp, params.v_batch_stride, params.page_block_size, n_loop_local, warp_seqq_limit, warp_seqkv_limit);
            // decode_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_warp, warp_offset_in_seqkv, 256);

            // Check_inf: empty split / all -1 tiles start at max=-inf. Without it,
            // (-inf)-(-inf) NaNs acc_o; epilogue then keeps NaN O (inv_sum=1).
            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(v_faker, k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_warp, params.v_batch_stride, params.page_block_size, n_loop_local, warp_seqq_limit, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0);
        // Empty split contract: -inf LSE and 0 O. rescale already writes -inf LSE
        // when sum==0/NaN, but leaves acc_o (NaN * inv_sum=1). Zero before store.
        if (!(scores_sum[0].f32[0] > 0.f)) {
            lse[0].f32[0] = -INFINITY;
            #pragma unroll
            for (int i = 0; i < (kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32); ++i) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    acc_o[i][min_tile_n].f32[0] = 0;
                    acc_o[i][min_tile_n].f32[1] = 0;
                    acc_o[i][min_tile_n].f32[2] = 0;
                    acc_o[i][min_tile_n].f32[3] = 0;
                }
            }
        }
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;
        if (params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, Is_even_MN, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(lse, params.softmax_lse_ptr, official_lse_row_offset, kv_head, lane_id, 0, kBlockM);
        }
        if (params.num_splits == 1) {
            Element* out = reinterpret_cast<Element*>(params.o_ptr) + official_accum_row_offset;
            prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN,
                Is_Interleave, false, Element, ElementAccum, 1>(
                    out, acc_o, 0, kv_head, lane_id, kHeadDimV, kBlockM);
            return;
        }
        float* o_ptr = reinterpret_cast<float *>(params.oaccum_ptr) + official_accum_row_offset;
        prefill_mla_epilogue_store_output_fp32<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN, ElementAccum, 1>(o_ptr, acc_o, 0, kv_head, lane_id, kHeadDimV, kBlockM);
    }
#endif
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, typename Params>
__global__ void __launch_bounds__(256, 1) flash_fwd_mla_decode_kernel_gfx938_msa_prefill_topk2048_fast_nopage_64_h4(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;

    {
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;
        constexpr bool Is_FlashMLA = !Is_prefix;

        int actual_seqlen_q = params.seqlen_q;
        if (m_block * kBlockM >= actual_seqlen_q) return;
        const int warp_seqq_limit = Is_even_MN ? 0 : actual_seqlen_q - m_block * kBlockM;

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        int* index_lds = (int *)(q_lds + 8 * 1024);

        const int query_idx = m_block;
        const int kv_head = warp_id;
        constexpr int real_topk = 2048;
        const int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;
        int seqlen_qv_stride = params.qv_row_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        int row_offset_q = bidb * int64_t(params.q_batch_stride) + query_idx * int64_t(params.q_token_stride);
        int row_offset_o = bidb * int64_t(params.o_batch_stride) + query_idx * int64_t(params.o_row_stride);
        int row_offset_lse = bidb * params.seqlen_q + m_block * kBlockM;
        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        vec4_uint qv_ptr;

        auto q_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        auto k_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto k_ptr_buffer = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // Head-agnostic K base for cooperative cross-warp head-swap load in QK.
        auto k_ptr_buffer_base = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.k_ptr));
        auto v_ptr = prepare_for_buffer_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto v_ptr_buffer = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto index_ptr_buffer = prepare_for_buffer_load<kHeadDim, int>(reinterpret_cast<int*>(index_ptr));

        // auto q_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        // if constexpr (!Is_FlashMLA)
        //     qv_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        // auto k_ptr = prepare_for_matrix_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // auto k_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // // Head-agnostic K base for cooperative cross-warp head-swap load in QK.
        // auto k_ptr_buffer_base = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.k_ptr));
        // auto v_ptr = prepare_for_matrix_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        // auto v_ptr_buffer = tcp_cache_swizzle_func<64, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        // auto index_ptr_buffer = tcp_cache_swizzle_func<0, int>(reinterpret_cast<int*>(index_ptr));

        // auto q_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
        // if constexpr (!Is_FlashMLA)
        //     qv_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        // auto k_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // auto k_ptr_buffer = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // auto k_ptr_buffer_base = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.k_ptr));
        // auto v_ptr = prepare_for_buffer_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        // auto v_ptr_buffer = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        // auto index_ptr_buffer = prepare_for_buffer_load<0, int>(reinterpret_cast<int*>(index_ptr));
        
        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;

        int tid = threadIdx.x % 64;

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];
        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }
            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    acc_o[i][min_tile_n].f32[0] = 0;
                    acc_o[i][min_tile_n].f32[1] = 0;
                    acc_o[i][min_tile_n].f32[2] = 0;
                    acc_o[i][min_tile_n].f32[3] = 0;
                }
            }
        }

        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];
        auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(q_ptr, q_lds, warp_id, seqlen_q_stride, warp_seqq_limit);
        QK_GEMM_FUNC_new(q_ptr, q_ptr, k_ptr_buffer, v_ptr_buffer, q_lds, k_lds, v_lds, q_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);

        auto QK_GEMM_FUNC = &qk_gemm_msa128_h4_topk2048_fast<NeedIndexGuard, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_h4_topk2048_fast<NeedIndexGuard, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN>;

        for (int n_block_loop = 0; n_block_loop < n_block_max; ++n_block_loop) {
            if ((n_block_loop % 4) == 0) {
                int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 256);
                int g_offset_s = n_block_loop * 64;
                int g_offset_v = tid * 4;
                inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
                flash::wait_buffer_data_arrived<true>(0);
                if constexpr (NeedIndexGuard) {
                    int index_offset = warp_id * 256 + tid * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int index_value = index_lds[index_offset + i];
                        index_lds[index_offset + i] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
                    }
                    flash::wait_all_warp_arrived();
                }
            }

            int n_loop_local = n_block_loop % 4;
            int warp_offset_in_seqkv = n_loop_local * kBlockN;
            int warp_seqkv_limit = Is_even_MN ? 0 : 2048 - n_block_loop * kBlockN;
            int* index_warp = index_lds + warp_id * 256;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer_base, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg, warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_lds, params.k_batch_stride, params.v_batch_stride, n_loop_local, params.k_head_stride, warp_seqq_limit, warp_seqkv_limit);

            if constexpr (NeedIndexGuard) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_warp, warp_offset_in_seqkv, 256);
            }

            prefill_mla_softmax_rescale_o<false, Is_causal, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o, warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride, index_warp, params.v_batch_stride, n_loop_local, warp_seqq_limit, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;
        if (params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, Is_even_MN, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(lse, params.softmax_lse_ptr, row_offset_lse, warp_id, lane_id, 0, actual_seqlen_q - m_block * kBlockM);
        }
        Element* o_ptr = reinterpret_cast<Element *>(params.o_ptr) + row_offset_o;
        prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, Is_even_MN, Is_Interleave, false, Element, ElementAccum, 1>(o_ptr, acc_o, m_block, warp_id, lane_id, seqlen_o_stride, actual_seqlen_q);
    }
#endif
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, typename Params>
__global__ void __launch_bounds__(512, 1) msa_prefill_nopage_64_h4bt(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;

    {
        const int bidb = blockIdx.z;
        const int kv_head = blockIdx.y;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;
        constexpr bool Is_FlashMLA = !Is_prefix;


        const int tokens_per_cta = kBlockM / params.ngroups;
        const int token_raw = m_block * tokens_per_cta + warp_id;
        const int s_q_total = params.seqlen_q / (params.ngroups * params.h_k);
        if (s_q_total <= 0) return;
        const bool warp_active = (token_raw < s_q_total);
        const int token_of_warp = warp_active ? token_raw : (s_q_total - 1);

        int actual_seqlen_q = params.seqlen_q;
        const int warp_seqq_limit = 0;   // not used by the h4 helpers we reuse

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        int* index_lds = (int *)(q_lds + 8 * 1024);

        constexpr int real_topk = 2048;
        const int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;
        int seqlen_qv_stride = params.qv_row_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + token_of_warp * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        const int q_head_start_of_warp = kv_head * params.ngroups;
        int row_offset_q_of_warp   = bidb * int64_t(params.q_batch_stride)
                                   + token_of_warp * int64_t(params.q_token_stride)
                                   + q_head_start_of_warp * int64_t(params.q_head_stride);
        int row_offset_o_of_warp   = bidb * int64_t(params.o_batch_stride)
                                   + token_of_warp * int64_t(params.o_row_stride)
                                   + q_head_start_of_warp * int64_t(params.o_head_stride);
        // LSE layout [s_q, h_q]; row = token * h_q + q_head_start.
        int row_offset_lse_of_warp = bidb * params.seqlen_q
                                   + token_of_warp * (params.ngroups * params.h_k)
                                   + q_head_start_of_warp;

        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        vec4_uint qv_ptr;
        auto q_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q_of_warp);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        auto k_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto k_ptr_buffer = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        // k_head_stride=0 will be passed to the QK helper below; k_ptr_buffer_base can be the same
        // as k_ptr_buffer since we no longer add a per-h_load head offset.
        auto k_ptr_buffer_base = k_ptr_buffer;
        auto v_ptr = prepare_for_buffer_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto v_ptr_buffer = prepare_for_buffer_load<kHeadDim, Element>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto index_ptr_buffer = prepare_for_buffer_load<kHeadDim, int>(reinterpret_cast<int*>(index_ptr));

        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;

        int tid = threadIdx.x % 64;

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];
        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }
            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    acc_o[i][min_tile_n].f32[0] = 0;
                    acc_o[i][min_tile_n].f32[1] = 0;
                    acc_o[i][min_tile_n].f32[2] = 0;
                    acc_o[i][min_tile_n].f32[3] = 0;
                }
            }
        }

        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];

        // Proven prefetch_q + new_q (tile K hardcoded 64). q_ptr is already at this
        // kv_head's 16 q-heads, so pass warp_id=0 to skip `warp_id * 16 * stride`.
        // Offset q_lds by the real warp so the 4 tokens do not collide on LDS slot 0.
        {
            auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
            Element* q_lds_warp = q_lds + warp_id * 16 * 64;
            prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(
                q_ptr, q_lds_warp, /*warp_id=*/0, seqlen_q_stride, warp_seqq_limit);
            QK_GEMM_FUNC_new(q_ptr, q_ptr, k_ptr_buffer, v_ptr_buffer, q_lds_warp, k_lds, v_lds, q_reg,
                             /*warp_id=*/0, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride,
                             index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);
        }

        auto QK_GEMM_FUNC = &qk_gemm_msa128_h4_topk2048_fast<NeedIndexGuard, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_h4_topk2048_fast<NeedIndexGuard, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN>;

        // auto QK_GEMM_FUNC = &qk_gemm_msa128_h4bt_topk2048_fast<NeedIndexGuard, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, 16, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
        // auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_h4bt_topk2048_fast<NeedIndexGuard, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN>;

        // Each warp's index_lds slot holds 256 ints; each QK iter consumes kBlockN ints.
        // Prefetch a fresh 256-int slot every N_ITERS_PER_PREFETCH iters, and the number of
        // valid index-guard entries per prefetch is (256 / N_ITERS_PER_PREFETCH) per iter.
        constexpr int N_ITERS_PER_PREFETCH = 256 / kBlockN;   // 4 when kBlockN=64, 2 when kBlockN=128
        for (int n_block_loop = 0; n_block_loop < n_block_max; ++n_block_loop) {
            if ((n_block_loop % N_ITERS_PER_PREFETCH) == 0) {
                // All warps (incl. clamped inactive) load — clamped inactives read valid (last-token)
                // indices, keeping the LDS slot populated so the QK helper's cross-slot gather is safe.
                int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 256);
                int g_offset_s = n_block_loop * kBlockN;
                int g_offset_v = tid * 4;
                inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
                flash::wait_buffer_data_arrived<true>(0);
                if constexpr (NeedIndexGuard) {
                    int index_offset = warp_id * 256 + tid * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int index_value = index_lds[index_offset + i];
                        index_lds[index_offset + i] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
                    }
                    flash::wait_all_warp_arrived();
                }
            }

            int n_loop_local = n_block_loop % N_ITERS_PER_PREFETCH;
            int warp_offset_in_seqkv = n_loop_local * kBlockN;
            int warp_seqkv_limit = 0;
            int* index_warp = index_lds + warp_id * 256;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer_base, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg,
                         warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride,
                         index_lds, params.k_batch_stride, params.v_batch_stride, n_loop_local,
                         /*k_head_stride=*/0, /*max_seq_q_offset=*/0, /*max_seq_k_offset=*/warp_seqkv_limit);

            if constexpr (NeedIndexGuard) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_warp, warp_offset_in_seqkv, 256);
            }

            prefill_mla_softmax_rescale_o<false, Is_causal, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o,
                                 warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride,
                                //  index_lds, params.v_batch_stride, n_loop_local, 0, warp_seqkv_limit);
                                index_warp, params.v_batch_stride, n_loop_local, 0, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;

        // Same mapping as old h4: O/LSE bases at this token's q-head 0, warp_id = kv_head
        // writes the 16 heads of that group. Inactive warps still participate in barriers
        // above; only the stores are gated.
        const int row_offset_o_token = bidb * int64_t(params.o_batch_stride)
                                     + token_of_warp * int64_t(params.o_row_stride);
        const int row_offset_lse_token = bidb * params.seqlen_q
                                       + token_of_warp * (params.ngroups * params.h_k);
        if (warp_active && params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, /*Is_even_MN=*/true, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(
                lse, params.softmax_lse_ptr, row_offset_lse_token, kv_head, lane_id, 0, kBlockM);
        }
        if (warp_active) {
            Element* o_ptr_token = reinterpret_cast<Element*>(params.o_ptr) + row_offset_o_token;
            prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, /*Is_even_MN=*/true, Is_Interleave, false, Element, ElementAccum, 1>(
                o_ptr_token, acc_o, /*m_block=*/0, kv_head, lane_id, seqlen_o_stride, kBlockM);
        }
    }
#endif
}

template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, typename Params, bool Indexed = false>
__global__ void __launch_bounds__(512, 1) msa_prefill_nopage_64_h4bt_n32_ss(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDim  = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    constexpr int WARP_N    = Kernel_traits::kWaveN;
    constexpr int STAGES    = Kernel_traits::STAGES;

    {
        const int bidb = blockIdx.z;
        const int kv_head = blockIdx.y;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;
        constexpr bool Is_FlashMLA = !Is_prefix;

        const int tokens_per_cta = kBlockM / params.ngroups;
        const int token_raw = m_block * tokens_per_cta + warp_id;
        const int s_q_total = params.seqlen_q / (params.ngroups * params.h_k);
        if (s_q_total <= 0) return;
        const bool warp_active = (token_raw < s_q_total);
        const int token_of_warp = warp_active ? token_raw : (s_q_total - 1);

        const int warp_seqq_limit = 0;

        extern __shared__ Element smem[];
        Element* q_lds = (Element*)&(smem);
        Element* k_lds = q_lds;
        Element* v_lds = q_lds;
        // K region 16KB (4 x 64x32 bf16), index after that (4KB) -> total 20KB + padding in 21KB launch.
        int* index_lds = (int *)(q_lds + 8 * 1024);

        constexpr int real_topk = 2048;
        const int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;
        int seqlen_qv_stride = params.qv_row_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + token_of_warp * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        const int q_head_start_of_warp = kv_head * params.ngroups;
        int64_t row_offset_q_of_warp   = bidb * int64_t(params.q_batch_stride)
                                   + token_of_warp * int64_t(params.q_token_stride)
                                   + q_head_start_of_warp * int64_t(params.q_head_stride);

        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        vec4_uint qv_ptr;
        auto q_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q_of_warp);
        if constexpr (!Is_FlashMLA)
            qv_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.qv_ptr) + 0);
        auto k_ptr = prepare_for_buffer_load<kHeadDim>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
        auto k_ptr_buffer = msa128_kv_descriptor<Indexed>(
            reinterpret_cast<Element*>(params.k_ptr) + row_offset_k, params.k_row_stride, params.seqlen_k);
        auto k_ptr_buffer_base = k_ptr_buffer;
        auto v_ptr = prepare_for_buffer_load<kHeadDimV>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v);
        auto v_ptr_buffer = msa128_kv_descriptor<Indexed>(
            reinterpret_cast<Element*>(params.v_ptr) + row_offset_v, params.v_row_stride, params.seqlen_k);
        auto index_ptr_buffer = prepare_for_buffer_load<kHeadDim, int>(reinterpret_cast<int*>(index_ptr));

        auto k_faker = reinterpret_cast<Element*>(params.k_ptr) + row_offset_k;

        int tid = threadIdx.x % 64;
        constexpr bool Paged = msa128_page_input<Params>;
        using Index = std::conditional_t<Paged, Msa128TileIndices, int*>;
        Msa128Page page{};
        if constexpr (Paged) {
            page = msa128_lookup_page(params, index_ptr, tid, bidb, token_of_warp);
        }

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 16) * (kBlockK / 32)][2];
        {
            constexpr int K_LOOP_COUNT = kHeadDimV / kBlockK;
            constexpr int M_WARP_COUNT = WARP_M / 16;
            constexpr int K_WARP_COUNT = kBlockK / 32;
            #pragma unroll
            for (int i = 0; i < M_WARP_COUNT; ++i) {
                scores_max[i].f32[0] = -INFINITY;
                scores_sum[i].f32[0] = 0;
            }
            #pragma unroll
            for (int i = 0; i < K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT; ++i) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    acc_o[i][min_tile_n].f32[0] = 0;
                    acc_o[i][min_tile_n].f32[1] = 0;
                    acc_o[i][min_tile_n].f32[2] = 0;
                    acc_o[i][min_tile_n].f32[3] = 0;
                }
            }
        }

        union_vec4_f16x2<Element> q_reg[(WARP_M * kBlockK) / (16 * 32) * (kHeadDim / kBlockK)];

        {
            auto QK_GEMM_FUNC_new = &qk_gemm_prefetch_v_mls_ds_576_512_nopage_64_new_q<kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA>;
            Element* q_lds_warp = q_lds + warp_id * 16 * 64;
            prefetch_q_to_lds_mls_ds_576_512<kHeadDim, kBlockM, 64, WARP_M, Element, Is_even_MN>(
                q_ptr, q_lds_warp, /*warp_id=*/0, seqlen_q_stride, warp_seqq_limit);
            QK_GEMM_FUNC_new(q_ptr, q_ptr, k_ptr_buffer, v_ptr_buffer, q_lds_warp, k_lds, v_lds, q_reg,
                             /*warp_id=*/0, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride,
                             index_ptr, params.k_batch_stride, params.v_batch_stride, warp_seqq_limit);
        }

        auto QK_GEMM_FUNC = &qk_gemm_msa128_h4bt_n32_ss_topk2048_fast<NeedIndexGuard, kHeadDim, kHeadDimV, kBlockM, kBlockN, 64, WARP_M, WARP_N, STAGES, Element, ElementAccum, Is_even_MN, Is_FlashMLA, Index, Indexed>;
        auto PV_GEMM_FUNC_IN_MASK = &pv_gemm_msa128_h4bt_n32_ss_topk2048_fast<NeedIndexGuard, false, kHeadDim, kHeadDimV, kBlockM, kHeadDimV, kBlockN, WARP_M, kHeadDimV, STAGES, Element, ElementAccum, Is_even_MN, Index, Indexed>;

        // All Q panels must be consumed before any wave reuses the LDS for KV.
        if constexpr (Paged) flash::wait_all_warp_arrived();
        constexpr int N_ITERS_PER_PREFETCH = 256 / kBlockN;
        for (int n_block_loop = 0; n_block_loop < n_block_max; ++n_block_loop) {
            Index index_warp;
            int n_loop_local;
            if constexpr (Paged) {
                const auto tile = msa128_page_tile<kBlockN>(page, n_block_loop);
                if (tile.count <= 0) continue;
                const int64_t base = tile.base;
                k_ptr_buffer_base = tcp_cache_swizzle_func<64, Element>(
                    reinterpret_cast<Element*>(params.k_ptr) + row_offset_k + base * seqlen_k_stride);
                v_ptr_buffer = tcp_cache_swizzle_func<64, Element>(
                    reinterpret_cast<Element*>(params.v_ptr) + row_offset_v + base * seqlen_v_stride);
                index_warp = {tile.count};
                n_loop_local = 0;
            } else {
                if ((n_block_loop % N_ITERS_PER_PREFETCH) == 0) {
                    int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 256);
                    int g_offset_s = n_block_loop * kBlockN;
                    int g_offset_v = tid * 4;
                    inline_buffer_load_dwordx4_lds(index_lds, index_ptr_buffer, lds_offset, g_offset_s, g_offset_v);
                    flash::wait_buffer_data_arrived<true>(0);
                    if constexpr (NeedIndexGuard) {
                        int index_offset = warp_id * 256 + tid * 4;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int index_value = index_lds[index_offset + i];
                            index_lds[index_offset + i] = (index_value < 0 || index_value >= params.seqlen_k) ? -1 : index_value;
                        }
                        flash::wait_all_warp_arrived();
                    }
                }
                n_loop_local = n_block_loop % N_ITERS_PER_PREFETCH;
                index_warp = index_lds + warp_id * 256;
            }
            int warp_offset_in_seqkv = n_loop_local * kBlockN;
            int warp_seqkv_limit = 0;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            QK_GEMM_FUNC(q_ptr, q_ptr, k_ptr_buffer_base, k_faker, q_lds, k_lds, v_lds, q_reg, s_reg,
                         warp_id, seqlen_qv_stride, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride,
                         index_warp, params.k_batch_stride, params.v_batch_stride, n_loop_local,
                         /*k_head_stride=*/0, /*max_seq_q_offset=*/0, /*max_seq_k_offset=*/warp_seqkv_limit);

            // The last QK panel has been consumed. Stage V during softmax.
            #pragma unroll
            for (int slot = 0; slot < 2; ++slot) {
                const int idx = flash::msa128_nonneg_index(
                    index_warp[n_loop_local * kBlockN + slot * 16 + tid / 4]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int off = warp_id * 1024 + slot * 512 + h * 256;
                    msa128_load_kv<Indexed>(v_lds, v_ptr_buffer, off, h * 16,
                                             tid % 4 * 4, idx, seqlen_v_stride);
                }
            }

            if constexpr (NeedIndexGuard) {
                prefill_dsa_apply_mask_gfx938<vec4_Accum<ElementAccum>, WARP_M, kBlockN, 1>(s_reg, index_warp, warp_offset_in_seqkv, 256);
            }

            // A row can start with a fully masked tile even in noncausal mode.
            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(s_reg, scores_max, scores_sum, acc_o, params.scale_softmax_log2);

            union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            prefill_mla_convert_pk_type<WARP_M, kBlockN, Element, ElementAccum, 1>(p_reg, s_reg);

            PV_GEMM_FUNC_IN_MASK(k_faker, k_ptr, v_ptr_buffer, q_lds, k_lds, v_lds, p_reg, acc_o,
                                 warp_id, seqlen_q_stride, seqlen_k_stride, seqlen_v_stride,
                                index_warp, params.v_batch_stride, n_loop_local, 0, warp_seqkv_limit);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(acc_o, lse, scores_max, scores_sum, params.scale_softmax, 0);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;

        const int row_offset_o_token = bidb * int64_t(params.o_batch_stride)
                                     + token_of_warp * int64_t(params.o_row_stride);
        const int row_offset_lse_token = bidb * params.seqlen_q
                                       + token_of_warp * (params.ngroups * params.h_k);
        if (warp_active && lane_id < WARP_M && params.scores_max_ptr != nullptr) {
            const int head = kv_head * WARP_M + lane_id;
            params.scores_max_ptr[row_offset_lse_token + head] =
                scores_max[0].f32[0] * params.scale_softmax;
        }
        if (warp_active && params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, /*Is_even_MN=*/true, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(
                lse, params.softmax_lse_ptr, row_offset_lse_token, kv_head, lane_id, 0, kBlockM);
        }
        if (warp_active) {
            Element* o_ptr_token = reinterpret_cast<Element*>(params.o_ptr) + row_offset_o_token;
            prefill_mla_epilogue_store_output<kHeadDimV, kBlockM, kBlockK, WARP_M, /*Is_even_MN=*/true, Is_Interleave, false, Element, ElementAccum, 1>(
                o_ptr_token, acc_o, /*m_block=*/0, kv_head, lane_id, seqlen_o_stride, kBlockM);
        }
    }
#endif
}

}  // namespace flash
