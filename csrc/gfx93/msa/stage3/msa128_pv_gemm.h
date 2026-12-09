#pragma once

// MSA 128/128 PV GEMM helpers (global scope, same as the DSA originals).
//
// MSA-only. pv_gemm_prefetch_k_mls_ds_128_128_nopage_64_new_999_topk2048_fast
// is the 64:1 companion of qk_gemm_msa128_nopage_64_new_777_topk2048_fast and
// is not present upstream.

#include "gfx93/prefill/sparse/dsa_mls/legacy/include/mla/gfx938/mla_qk_gemm_utils_mls_ds.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/mla/gfx938/mla_pv_gemm_utils_mls_ds.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/static_switch.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/intrinsic_mls_ds.h"
#include "gfx93/msa/common/msa_utils.h"

template<bool NeedIndexGuard, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_prefetch_k_mls_ds_128_128_nopage_64_new_999_topk2048_fast(
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    constexpr int WARP_NUM = kBlockM * kBlockN / (WARP_M * WARP_N);
    constexpr int WARP_K   = 16;
    constexpr int READ_ONCE_COUNT = 16 * 32;
    constexpr int kHeadDimV_OPT = WARP_N;          // 256 for DSA 512V, 128 for MSA 128V
    constexpr int V_LDS_LOAD_NUM  = (kHeadDimV_OPT * WARP_K) / READ_ONCE_COUNT;
    constexpr int V_LOAD_REQUESTS = V_LDS_LOAD_NUM / WARP_NUM;
    constexpr int ELEMENT_BYTES   = sizeof(Element);
    static_assert (kBlockK >= 32, "Error: pv gemm kBlockK must be equal or greater than 32");
    static_assert (kBlockM >= WARP_M, "Error: pv gemm kBlockM must be equal or greater than WARP_M");
    static_assert (kBlockN == WARP_N, "Error: pv gemm kBlockN must be equal to WARP_N");
    static_assert (WARP_K == 16 and "Error: To simplify, only WARP_K = 32 is supported!");
    static_assert (WARP_M == 16 and "Error: To simplify, only WARP_M = 16 is supported!");
    static_assert ((WARP_N == 256 || WARP_N == 128) and "Error: PV WARP_N must be 256 or 128");

    // 计算 V lds 起始偏移量
    int v_lds_base = reinterpret_cast<size_t>(v_lds);

    int tid = threadIdx.x % 64;
    // 128V: WARP_N=128, 每 warp 只需 4 个 v_reg（128/32=4）
    union_vec4_f16x2<Element> v_reg[WARP_N / 32];

    // MLS
    vec4_uint v_srsrc;
    v_srsrc[0] = v_ptr[0];
    v_srsrc[1] = v_ptr[1];
    v_srsrc[2] = seqlen_v_stride; // stride
    v_srsrc[3] = 0;

    int index_topk[4];
    index_topk[0] = index_ptr[(n_loop_real * 64) + 0 * 16 + (tid / 4)];
    index_topk[1] = index_ptr[(n_loop_real * 64) + 1 * 16 + (tid / 4)];
    index_topk[2] = index_ptr[(n_loop_real * 64) + 2 * 16 + (tid / 4)];
    index_topk[3] = index_ptr[(n_loop_real * 64) + 3 * 16 + (tid / 4)];

    index_topk[0] = flash::msa128_nonneg_index(index_topk[0]);
    index_topk[1] = flash::msa128_nonneg_index(index_topk[1]);
    index_topk[2] = flash::msa128_nonneg_index(index_topk[2]);
    index_topk[3] = flash::msa128_nonneg_index(index_topk[3]);

    // 128V：每次只需一个 buffer load（去掉 lds_offset_2 / g_offset_s_2）
    int lds_offset = __builtin_amdgcn_readfirstlane((warp_id * 32 * 16) * ELEMENT_BYTES / 4);
    int g_offset_v = tid % 4 * 4 + index_topk[0] * seqlen_v_stride * ELEMENT_BYTES / 4;
    int g_offset_s = warp_id * 32 * ELEMENT_BYTES / 4;
    flash::wait_all_warp_arrived();
    inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v); 

    int lds_stage_id = 1;

    // 循环：kHeadDimV/kBlockN=1，共 4 次（4 个 token group），每次：
    //   1 buffer load（下一个 token 组的 V）, 2 DS_READ（当前 stage）, 4 MMAC（当前 token 组）
    // total_loop=1: MMAC token_grp[0](p_reg[0][0]), load token_grp[1]
    // total_loop=2: MMAC token_grp[1](p_reg[0][1]), load token_grp[2]
    // total_loop=3: MMAC token_grp[2](p_reg[1][0]), load token_grp[3]
    // After loop:   MMAC token_grp[3](p_reg[1][1])
    for(int total_loop = 1; total_loop < (kHeadDimV / kBlockN) * 4; ++total_loop) {
            
        {
            // 加载下一个 token 组（index_topk[total_loop]），列偏移固定（128V 只有一列块）
            g_offset_v = tid % 4 * 4 + index_topk[total_loop] * seqlen_v_stride * ELEMENT_BYTES / 4;
            lds_offset = __builtin_amdgcn_readfirstlane((lds_stage_id * WARP_K * WARP_N + warp_id * 32 * 16) * ELEMENT_BYTES / 4);
            g_offset_s = warp_id * 32 * ELEMENT_BYTES / 4;  // 固定列偏移：128V 单列块，不循环
            flash::wait_all_warp_arrived();
            inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v); 
        }

        // V_LOAD_REQUESTS = (WARP_N * WARP_K) / READ_ONCE_COUNT / WARP_NUM = 1 for 128V
        flash::wait_buffer_data_arrived<true>(V_LOAD_REQUESTS);

        lds_stage_id ^= 1;
        int stage_id = 0;

        // DS_READ 第一个 32×32 tile（stage 的前半 1024 字节 = warp0+warp1 数据 = V col 0..63）
        {
            int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64) * ELEMENT_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
        }

        // DS_READ 第二个 32×32 tile（stage 的后半，偏移 2048 字节 = warp2+warp3 数据 = V col 64..127）
        stage_id ^= 1;
        {
            int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64 + 16 * 64) * ELEMENT_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
        }

        // 等第一个 DS_READ 完成（还有 2 个 op 未完成）
        flash::wait_lds_data_arrived<false>(2);

        // MMAC：使用正确的 p_reg（当前 token 组 = total_loop - 1）
        // p_reg[(total_loop-1)/2][((total_loop-1)%2)]：
        //   total_loop=1 → p_reg[0][0]，total_loop=2 → p_reg[0][1]，total_loop=3 → p_reg[1][0]
        stage_id ^= 1;  // → 0，v_reg[0](V col 0..31), v_reg[1](V col 32..63)
        { 
            int min_tile_nk = 0;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 0;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }

        { 
            int min_tile_nk = 1;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 1;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }

        flash::wait_lds_data_arrived<false>(0);

        stage_id ^= 1;  // → 1，v_reg[2](V col 64..95), v_reg[3](V col 96..127)
        { 
            int min_tile_nk = 0;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 2;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }

        { 
            int min_tile_nk = 1;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 3;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }

    // 等最后一个 V 的 buffer load 完成
    flash::wait_buffer_data_arrived<true>(0);

    lds_stage_id ^= 1;
    int stage_id = 0;

    // K DS（最后一轮）
    {
        int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64) * ELEMENT_BYTES;
        DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
    }

    // K DS PRE（最后一轮）
    stage_id ^= 1;
    {
        int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64 + 16 * 64) * ELEMENT_BYTES;
        DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
    }

    // Wait DS
    flash::wait_lds_data_arrived<false>(2);

    // MMAC（最后一轮，使用 p_reg[1][1]）
    stage_id ^= 1;  // → 0
    { 
        int min_tile_nk = 0;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 0;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

    { 
        int min_tile_nk = 1;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 1;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

    flash::wait_lds_data_arrived<false>(0);

    // Prefetch next K chunk (for QK GEMM in next n_block_loop)
    int abc[1];
    int index_topk_qk = index_ptr[(((n_loop_real+1) % 16) * 64) + warp_id * 16];
    int offset_m = index_topk_qk * seqlen_k_stride;
    auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m)); 
    inline_s_load_dword(abc[0], g_abc, 0); 

    stage_id ^= 1;  // → 1
    { 
        int min_tile_nk = 0;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 2;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

    { 
        int min_tile_nk = 1;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 3;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

}

template<bool NeedIndexGuard, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_h4_topk2048_fast(
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    // 从 64:1 pv_gemm_prefetch_k_mls_ds_128_128_nopage_64_new_999_topk2048_fast 复制。
    // 64:1: 4 warp 合作 load 128 V-col，2-stage token-group prefetch，DS_READ 两块 32x32 overlap MMAC。
    // 64:4: 每个 warp 独立做完整 128-col；LDS 只能放下 64-col x 2-stage x 4 warp = 16KB，
    //       所以拆成 v_pass=0/1 各 64-col。控制流仍是 64:1 的 prologue + total_loop=1..3 + drain。
    static_assert (WARP_M == 16, "MSA128 h4 PV: WARP_M must be 16");
    static_assert (kHeadDimV == 128, "MSA128 h4 PV: kHeadDimV must be 128");
    // In this helper, template kBlockK aliases the kernel_traits kBlockN (the KV tile length along
    // the N axis of QK). Original was 64 (→ 4 token-groups of 16); we now also support 128 (→ 8 groups).
    static_assert (kBlockK == 64 || kBlockK == 128, "MSA128 h4 PV: only kBlockK in {64,128} is supported");
    constexpr int N_GROUPS = kBlockK / 16;
    static_assert (N_GROUPS == 4 || N_GROUPS == 8, "MSA128 h4 PV: N_GROUPS must be 4 or 8");
    // For the trailing s_load prefetch of the next block's first K index, stride between
    // consecutive n_blocks in the index array equals kBlockK (aliased to kernel's kBlockN).
    // Within index_lds we hold 4*64=256 ints per warp; that equals 2*128 too, so the
    // wraparound modulus stays the same total slots / current block size.
    constexpr int N_BLOCKS_IN_INDEX_SLOT = 256 / kBlockK;   // 4 when kBlockK=64, 2 when kBlockK=128

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int WARP_K = 16;
    constexpr int TILE_N = 64;
    constexpr int STAGE_ELEMS = WARP_K * TILE_N;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_V_BYTES = 2 * STAGE_BYTES;
    constexpr int V_LOAD_REQUESTS = 2;

    int v_lds_base = reinterpret_cast<size_t>(v_lds);
    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[2];

    int index_topk[N_GROUPS];
    #pragma unroll
    for (int i = 0; i < N_GROUPS; ++i) {
        index_topk[i] = flash::msa128_nonneg_index(
            index_ptr[(n_loop_real * kBlockK) + i * 16 + (tid / 4)]);
    }

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        int g_offset_v = tid % 4 * 4 + index_topk[0] * seqlen_v_stride * ELEMENT_BYTES / 4;
        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                warp_id * (WARP_V_BYTES / 4) + col_part * 32 * 16 * ELEMENT_BYTES / 4);
            int g_offset_s = v_pass * 32 + col_part * 16;
            inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        int lds_stage_id = 1;

        for (int total_loop = 1; total_loop < N_GROUPS; ++total_loop) {
            {
                g_offset_v = tid % 4 * 4 + index_topk[total_loop] * seqlen_v_stride * ELEMENT_BYTES / 4;
                flash::wait_all_warp_arrived();
                #pragma unroll
                for (int col_part = 0; col_part < 2; ++col_part) {
                    int lds_offset = __builtin_amdgcn_readfirstlane(
                        (lds_stage_id * STAGE_ELEMS + warp_id * 2 * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
                    int g_offset_s = v_pass * 32 + col_part * 16;
                    inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
                }
            }

            flash::wait_buffer_data_arrived<true>(V_LOAD_REQUESTS);

            lds_stage_id ^= 1;

            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);

            flash::wait_lds_data_arrived<false>(1);
            int p_i = total_loop - 1;
            {
                int min_tile_nk = 0;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
            flash::wait_lds_data_arrived<false>(0);
            {
                int min_tile_nk = 1;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
        }

        flash::wait_buffer_data_arrived<true>(0);

        lds_stage_id ^= 1;
        {
            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);
        }

        flash::wait_lds_data_arrived<false>(1);

        if (v_pass == 1) {
            int abc[1];
            int index_topk_qk = flash::msa128_nonneg_index(
                index_ptr[(((n_loop_real + 1) % N_BLOCKS_IN_INDEX_SLOT) * kBlockK)]);
            int offset_m = index_topk_qk * seqlen_k_stride;
            auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m));
            inline_s_load_dword(abc[0], g_abc, 0);
        }

        {
            int min_tile_nk = 0;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            constexpr int P_LAST_I = N_GROUPS - 1;   // drain uses the last token group
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[P_LAST_I / 2][P_LAST_I % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            int min_tile_nk = 1;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            constexpr int P_LAST_I = N_GROUPS - 1;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[P_LAST_I / 2][P_LAST_I % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }
}

template<bool NeedIndexGuard, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_h4bt_n32_ss_topk2048_fast(
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    static_assert (WARP_M == 16, "MSA128 h4bt n32_ss PV: WARP_M must be 16");
    static_assert (kHeadDimV == 128, "MSA128 h4bt n32_ss PV: kHeadDimV must be 128");
    static_assert (kBlockK == 64 || kBlockK == 128, "MSA128 h4bt n32_ss PV: only kBlockK in {64,128}");
    constexpr int N_GROUPS = kBlockK / 16;
    static_assert (N_GROUPS == 4 || N_GROUPS == 8, "MSA128 h4bt n32_ss PV: N_GROUPS must be 4 or 8");
    constexpr int N_BLOCKS_IN_INDEX_SLOT = 256 / kBlockK;

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int WARP_K = 16;
    constexpr int TILE_N = 64;
    constexpr int STAGE_ELEMS = WARP_K * TILE_N;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_V_BYTES = 2 * STAGE_BYTES;
    constexpr int V_LOAD_REQUESTS = 2;

    int v_lds_base = reinterpret_cast<size_t>(v_lds);
    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[2];

    int index_topk[N_GROUPS];
    #pragma unroll
    for (int i = 0; i < N_GROUPS; ++i) {
        index_topk[i] = flash::msa128_nonneg_index(
            index_ptr[(n_loop_real * kBlockK) + i * 16 + (tid / 4)]);
    }

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        int g_offset_v = tid % 4 * 4 + index_topk[0] * seqlen_v_stride * ELEMENT_BYTES / 4;
        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                warp_id * (WARP_V_BYTES / 4) + col_part * 32 * 16 * ELEMENT_BYTES / 4);
            int g_offset_s = v_pass * 32 + col_part * 16;
            inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        int lds_stage_id = 1;

        for (int total_loop = 1; total_loop < N_GROUPS; ++total_loop) {
            {
                g_offset_v = tid % 4 * 4 + index_topk[total_loop] * seqlen_v_stride * ELEMENT_BYTES / 4;
                flash::wait_all_warp_arrived();
                #pragma unroll
                for (int col_part = 0; col_part < 2; ++col_part) {
                    int lds_offset = __builtin_amdgcn_readfirstlane(
                        (lds_stage_id * STAGE_ELEMS + warp_id * 2 * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
                    int g_offset_s = v_pass * 32 + col_part * 16;
                    inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
                }
            }

            flash::wait_buffer_data_arrived<true>(V_LOAD_REQUESTS);

            lds_stage_id ^= 1;

            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);

            flash::wait_lds_data_arrived<false>(1);
            int p_i = total_loop - 1;
            {
                int min_tile_nk = 0;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
            flash::wait_lds_data_arrived<false>(0);
            {
                int min_tile_nk = 1;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
        }

        flash::wait_buffer_data_arrived<true>(0);

        lds_stage_id ^= 1;
        {
            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);
        }

        flash::wait_lds_data_arrived<false>(1);

        if (v_pass == 1) {
            int abc[1];
            int index_topk_qk = flash::msa128_nonneg_index(
                index_ptr[(((n_loop_real + 1) % N_BLOCKS_IN_INDEX_SLOT) * kBlockK)]);
            int offset_m = index_topk_qk * seqlen_k_stride;
            auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m));
            inline_s_load_dword(abc[0], g_abc, 0);
        }

        {
            int min_tile_nk = 0;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            constexpr int P_LAST_I = N_GROUPS - 1;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[P_LAST_I / 2][P_LAST_I % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            int min_tile_nk = 1;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            constexpr int P_LAST_I = N_GROUPS - 1;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[P_LAST_I / 2][P_LAST_I % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }
}

template<bool NeedIndexGuard, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_h4bt_topk2048_fast(
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_lds_base,
        int batch_stride,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    static_assert (WARP_M == 16, "MSA128 h4bt PV: WARP_M must be 16");
    static_assert (kHeadDimV == 128, "MSA128 h4bt PV: kHeadDimV must be 128");
    static_assert (kBlockK == 64 || kBlockK == 128, "MSA128 h4bt PV: only kBlockK in {64,128} is supported");
    constexpr int N_GROUPS = kBlockK / 16;
    static_assert (N_GROUPS == 4 || N_GROUPS == 8, "MSA128 h4bt PV: N_GROUPS must be 4 or 8");
    constexpr int N_TILES = N_GROUPS * 2;
    constexpr int N_BLOCKS_IN_INDEX_SLOT = 256 / kBlockK;

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int BLOCK_ELEMS = 16 * 64;          // 一块 64×16
    constexpr int STAGE_ELEMS = BLOCK_ELEMS * 4;  // 一拍 4 块
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int BLOCK_BYTES = BLOCK_ELEMS * ELEMENT_BYTES;
    constexpr int INDEX_H_STRIDE = 256;
    // 每 warp 每拍 4 笔 dwordx4：4 块 V × 本 warp 的 1 条 32-col。
    // ping-pong：wait(4) = 刚发出的 4 笔还在飞，上一拍 4 笔已进 LDS。
    constexpr int V_LOAD_REQUESTS = 4;

    int v_lds_base = reinterpret_cast<size_t>(v_lds);
    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[2];
    const int col_part = warp_id & 1;

    int v_stage_id = 0;

    // ---- prologue：发 tile 0（G0 前 64）进 stage 0。4 条 wave 都发，无 owner-if。
    {
        constexpr int t = 0;
        const int i_group = t / 2;
        const int g_offset_s = col_part * 16;
        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int block = 0; block < 4; ++block) {
            int* index_ptr_h = index_lds_base + block * INDEX_H_STRIDE;
            int idx_raw = index_ptr_h[(n_loop_real * kBlockK) + i_group * 16 + (tid / 4)];
            int idx = flash::msa128_nonneg_index(idx_raw);
            int g_offset_v = tid % 4 * 4
                           + idx * seqlen_v_stride * ELEMENT_BYTES / 4;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (v_stage_id * STAGE_ELEMS
                 + block * BLOCK_ELEMS
                 + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
        }
    }

    #pragma unroll 1
    for (int t = 0; t < N_TILES - 1; ++t) {
        v_stage_id ^= 1;
        const int i_group_next = (t + 1) / 2;
        const int g_offset_s_next = (((t + 1) & 1) ? 32 : 0) + col_part * 16;
        #pragma unroll
        for (int block = 0; block < 4; ++block) {
            int* index_ptr_h = index_lds_base + block * INDEX_H_STRIDE;
            int idx_raw = index_ptr_h[(n_loop_real * kBlockK) + i_group_next * 16 + (tid / 4)];
            int idx = flash::msa128_nonneg_index(idx_raw);
            int g_offset_v = tid % 4 * 4
                           + idx * seqlen_v_stride * ELEMENT_BYTES / 4;
            int lds_offset = __builtin_amdgcn_readfirstlane(
                (v_stage_id * STAGE_ELEMS
                 + block * BLOCK_ELEMS
                 + col_part * 32 * 16) * ELEMENT_BYTES / 4);
            inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s_next, g_offset_v);
        }

        // 上一拍 4 笔已落地；本拍 4 笔还在飞。
        flash::wait_buffer_data_arrived<true>(V_LOAD_REQUESTS);

        v_stage_id ^= 1;
        const int i_group = t / 2;
        const int v_pass = t & 1;
        {
            int v_lds_load_offset = v_lds_base + v_stage_id * STAGE_BYTES + warp_id * BLOCK_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);
        }
        flash::wait_lds_data_arrived<false>(1);
        {
            int min_tile_nk = 0;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[i_group / 2][i_group % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            int min_tile_nk = 1;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[i_group / 2][i_group % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        v_stage_id ^= 1;
    }

    // ---- drain：收完最后 4 笔，MMA 最后一拍。
    flash::wait_buffer_data_arrived<true>(0);
    {
        constexpr int t = N_TILES - 1;
        const int i_group = t / 2;
        const int v_pass = t & 1;
        {
            int v_lds_load_offset = v_lds_base + v_stage_id * STAGE_BYTES + warp_id * BLOCK_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);
        }
        flash::wait_lds_data_arrived<false>(1);
        {
            int* index_warp = index_lds_base + warp_id * INDEX_H_STRIDE;
            int abc[1];
            int index_topk_qk = flash::msa128_nonneg_index(
                index_warp[(((n_loop_real + 1) % N_BLOCKS_IN_INDEX_SLOT) * kBlockK)]);
            int offset_m = index_topk_qk * seqlen_k_stride;
            auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m));
            inline_s_load_dword(abc[0], g_abc, 0);
        }
        {
            int min_tile_nk = 0;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[i_group / 2][i_group % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            int min_tile_nk = 1;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[i_group / 2][i_group % 2].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }
}

template<bool DecodeCLoad, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_decode_nopage_64_new_999(
        Element* v_ptr_raw,
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int page_block_size,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    constexpr int WARP_NUM = kBlockM * kBlockN / (WARP_M * WARP_N);
    constexpr int WARP_K   = 16;
    constexpr int READ_ONCE_COUNT = 16 * 32;
    constexpr int kHeadDimV_OPT = WARP_N;
    constexpr int V_LDS_LOAD_NUM  = (kHeadDimV_OPT * WARP_K) / READ_ONCE_COUNT;
    constexpr int V_LOAD_REQUESTS = V_LDS_LOAD_NUM / WARP_NUM;
    constexpr int ELEMENT_BYTES   = sizeof(Element);
    static_assert (kBlockK >= 32, "Error: pv gemm kBlockK must be equal or greater than 32");
    static_assert (kBlockM >= WARP_M, "Error: pv gemm kBlockM must be equal or greater than WARP_M");
    static_assert (kBlockN == WARP_N, "Error: pv gemm kBlockN must be equal to WARP_N");
    static_assert (WARP_K == 16 and "Error: To simplify, only WARP_K = 16 is supported!");
    static_assert (WARP_M == 16 and "Error: To simplify, only WARP_M = 16 is supported!");
    static_assert (WARP_N == 128, "MSA128 decode PV: WARP_N must be 128");

    int v_lds_base = reinterpret_cast<size_t>(v_lds);

    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[WARP_N / 32];

    vec4_uint v_srsrc;
    v_srsrc[0] = v_ptr[0];
    v_srsrc[1] = v_ptr[1];
    v_srsrc[2] = seqlen_v_stride;
    v_srsrc[3] = 0;

    int index_raw[4];
    index_raw[0] = index_ptr[(n_loop_real * 64) + 0 * 16 + (tid / 4)];
    index_raw[1] = index_ptr[(n_loop_real * 64) + 1 * 16 + (tid / 4)];
    index_raw[2] = index_ptr[(n_loop_real * 64) + 2 * 16 + (tid / 4)];
    index_raw[3] = index_ptr[(n_loop_real * 64) + 3 * 16 + (tid / 4)];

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

    using uint4_t = unsigned int __attribute__((ext_vector_type(4)));
    const uint4_t zero4 = {0u, 0u, 0u, 0u};
    int lane_dword = tid % 4 * 4;
    int lds_offset = __builtin_amdgcn_readfirstlane((warp_id * 32 * 16) * ELEMENT_BYTES / 4);
    int g_offset_s = warp_id * 32 * ELEMENT_BYTES / 4;
    int index_block = index_topk[0] / page_block_size;
    int index_offset = index_topk[0] - index_block * page_block_size;
    flash::wait_all_warp_arrived();
    if constexpr (DecodeCLoad) {
        const int64_t token_base_elem = int64_t(index_block) * batch_stride + int64_t(index_offset) * seqlen_v_stride;
        const int64_t src_elem = token_base_elem + int64_t(g_offset_s + lane_dword) * 4 / ELEMENT_BYTES;
        const int64_t dst_elem = int64_t(lds_offset) * 4 / ELEMENT_BYTES + int64_t(tid) * 16 / ELEMENT_BYTES;
        *reinterpret_cast<uint4_t*>(v_lds + dst_elem) = invalid_topk[0] ? zero4 : *reinterpret_cast<const uint4_t*>(v_ptr_raw + src_elem);
    } else {
        inline_buffer_load_dwordx4_idxen_lds(v_lds, v_ptr, lds_offset, index_topk[0], g_offset_s, lane_dword);
    }

    int lds_stage_id = 1;

    for(int total_loop = 1; total_loop < (kHeadDimV / kBlockN) * 4; ++total_loop) {

        {
            index_block = index_topk[total_loop] / page_block_size;
            index_offset = index_topk[total_loop] - index_block * page_block_size;
            lds_offset = __builtin_amdgcn_readfirstlane((lds_stage_id * WARP_K * WARP_N + warp_id * 32 * 16) * ELEMENT_BYTES / 4);
            g_offset_s = warp_id * 32 * ELEMENT_BYTES / 4;
            flash::wait_all_warp_arrived();
            if constexpr (DecodeCLoad) {
                const int64_t token_base_elem = int64_t(index_block) * batch_stride + int64_t(index_offset) * seqlen_v_stride;
                const int64_t src_elem = token_base_elem + int64_t(g_offset_s + lane_dword) * 4 / ELEMENT_BYTES;
                const int64_t dst_elem = int64_t(lds_offset) * 4 / ELEMENT_BYTES + int64_t(tid) * 16 / ELEMENT_BYTES;
                *reinterpret_cast<uint4_t*>(v_lds + dst_elem) = invalid_topk[total_loop] ? zero4 : *reinterpret_cast<const uint4_t*>(v_ptr_raw + src_elem);
            } else {
                inline_buffer_load_dwordx4_idxen_lds(v_lds, v_ptr, lds_offset, index_topk[total_loop], g_offset_s, lane_dword);
            }
        }

        if constexpr (DecodeCLoad) {
            flash::wait_all_warp_arrived();
        } else {
            flash::wait_buffer_data_arrived<true>(V_LOAD_REQUESTS);
        }

        lds_stage_id ^= 1;
        int stage_id = 0;

        {
            int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64) * ELEMENT_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
        }

        stage_id ^= 1;
        {
            int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64 + 16 * 64) * ELEMENT_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
        }

        flash::wait_lds_data_arrived<false>(2);

        stage_id ^= 1;
        {
            int min_tile_nk = 0;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 0;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }

        {
            int min_tile_nk = 1;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 1;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }

        flash::wait_lds_data_arrived<false>(0);

        stage_id ^= 1;
        {
            int min_tile_nk = 0;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 2;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }

        {
            int min_tile_nk = 1;
            #pragma unroll
            for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                int pv_tile_id = 3;
                int v_tile_id = stage_id * 2 + min_tile_nk;
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[(total_loop - 1) / 2][((total_loop - 1) % 2)].f16x4,
                    v_reg[v_tile_id].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }

    flash::wait_buffer_data_arrived<true>(0);

    lds_stage_id ^= 1;
    int stage_id = 0;

    {
        int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64) * ELEMENT_BYTES;
        DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
    }

    stage_id ^= 1;
    {
        int v_lds_load_offset = v_lds_base + (lds_stage_id * WARP_N * WARP_K + 0 * 16 * 64 + 16 * 64) * ELEMENT_BYTES;
        DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[stage_id * 2].f16, v_reg[stage_id * 2 + 1].f16, false);
    }

    flash::wait_lds_data_arrived<false>(2);

    stage_id ^= 1;
    {
        int min_tile_nk = 0;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 0;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

    {
        int min_tile_nk = 1;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 1;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

    flash::wait_lds_data_arrived<false>(0);

    int abc[1];
    int index_topk_qk = index_ptr[(((n_loop_real+1) % 16) * 64) + warp_id * 16];
    int offset_m = index_topk_qk * seqlen_k_stride;
    auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m));
    inline_s_load_dword(abc[0], g_abc, 0);

    stage_id ^= 1;
    {
        int min_tile_nk = 0;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 2;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }

    {
        int min_tile_nk = 1;
        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            int pv_tile_id = 3;
            int v_tile_id = stage_id * 2 + min_tile_nk;
            pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                p_reg[1][1].f16x4,
                v_reg[v_tile_id].f16x4[min_tile_n],
                pv_reg[pv_tile_id][min_tile_n].f32);
        }
    }
}

template<bool DecodeCLoad, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_decode_h4_nopage_64_new_999(
        Element* v_ptr_raw,
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int page_block_size,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    static_assert (WARP_M == 16, "MSA128 decode h4 PV: WARP_M must be 16");
    static_assert (kHeadDimV == 128, "MSA128 decode h4 PV: kHeadDimV must be 128");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int WARP_K = 16;
    constexpr int TILE_N = 64;
    constexpr int STAGE_ELEMS = WARP_K * TILE_N;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_V_BYTES = 2 * STAGE_BYTES;
    constexpr int V_LOAD_REQUESTS = 2;

    int v_lds_base = reinterpret_cast<size_t>(v_lds);
    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[2];

    int index_topk[4];
    index_topk[0] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 0 * 16 + (tid / 4)]);
    index_topk[1] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 1 * 16 + (tid / 4)]);
    index_topk[2] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 2 * 16 + (tid / 4)]);
    index_topk[3] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 3 * 16 + (tid / 4)]);

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        int g_offset_v = tid % 4 * 4 + index_topk[0] * seqlen_v_stride * ELEMENT_BYTES / 4;
        flash::wait_all_warp_arrived();
        #pragma unroll
        for (int col_part = 0; col_part < 2; ++col_part) {
            int lds_offset = __builtin_amdgcn_readfirstlane(
                warp_id * (WARP_V_BYTES / 4) + col_part * 32 * 16 * ELEMENT_BYTES / 4);
            int g_offset_s = v_pass * 32 + col_part * 16;
            inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
        }

        int lds_stage_id = 1;

        for (int total_loop = 1; total_loop < 4; ++total_loop) {
            {
                g_offset_v = tid % 4 * 4 + index_topk[total_loop] * seqlen_v_stride * ELEMENT_BYTES / 4;
                flash::wait_all_warp_arrived();
                #pragma unroll
                for (int col_part = 0; col_part < 2; ++col_part) {
                    int lds_offset = __builtin_amdgcn_readfirstlane(
                        (lds_stage_id * STAGE_ELEMS + warp_id * 2 * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
                    int g_offset_s = v_pass * 32 + col_part * 16;
                    inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
                }
            }

            flash::wait_buffer_data_arrived<true>(V_LOAD_REQUESTS);

            lds_stage_id ^= 1;

            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);

            flash::wait_lds_data_arrived<false>(1);
            int p_i = total_loop - 1;
            {
                int min_tile_nk = 0;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
            flash::wait_lds_data_arrived<false>(0);
            {
                int min_tile_nk = 1;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
        }

        flash::wait_buffer_data_arrived<true>(0);

        lds_stage_id ^= 1;
        {
            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);
        }

        flash::wait_lds_data_arrived<false>(1);

        if (v_pass == 1) {
            int abc[1];
            int index_topk_qk = flash::msa128_nonneg_index(
                index_ptr[(((n_loop_real + 1) % 4) * 64)]);
            int offset_m = index_topk_qk * seqlen_k_stride;
            auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m));
            inline_s_load_dword(abc[0], g_abc, 0);
        }

        {
            int min_tile_nk = 0;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[1][1].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            int min_tile_nk = 1;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[1][1].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }
}

template<bool DecodeCLoad, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_decode_h4_nopage_64_new_999_1(
        Element* v_ptr_raw,
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int page_block_size,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    static_assert (WARP_M == 16, "MSA128 decode h4 PV: WARP_M must be 16");
    static_assert (kHeadDimV == 128, "MSA128 decode h4 PV: kHeadDimV must be 128");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int WARP_K = 16;
    constexpr int TILE_N = 64;
    constexpr int STAGE_ELEMS = WARP_K * TILE_N;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_V_BYTES = 2 * STAGE_BYTES;
    constexpr int V_LOAD_REQUESTS = 2;

    int v_lds_base = reinterpret_cast<size_t>(v_lds);
    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[2];

    int index_topk[4];
    index_topk[0] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 0 * 16 + (tid / 4)]);
    index_topk[1] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 1 * 16 + (tid / 4)]);
    index_topk[2] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 2 * 16 + (tid / 4)]);
    index_topk[3] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 3 * 16 + (tid / 4)]);

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        int g_offset_v = tid % 4 * 4 + index_topk[0] * seqlen_v_stride * ELEMENT_BYTES / 4;
        // flash::wait_all_warp_arrived();
        if(v_pass == 1) {
            #pragma unroll
            for (int col_part = 0; col_part < 2; ++col_part) {
                int lds_offset = __builtin_amdgcn_readfirstlane(
                    warp_id * (WARP_V_BYTES / 4) + col_part * 32 * 16 * ELEMENT_BYTES / 4);
                int g_offset_s = v_pass * 32 + col_part * 16;
                inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
            }
        }
        
        int lds_stage_id = 1;

        for (int total_loop = 1; total_loop < 4; ++total_loop) {
            {
                g_offset_v = tid % 4 * 4 + index_topk[total_loop] * seqlen_v_stride * ELEMENT_BYTES / 4;
                // flash::wait_all_warp_arrived();
                #pragma unroll
                for (int col_part = 0; col_part < 2; ++col_part) {
                    int lds_offset = __builtin_amdgcn_readfirstlane(
                        (lds_stage_id * STAGE_ELEMS + warp_id * 2 * STAGE_ELEMS + col_part * 32 * 16) * ELEMENT_BYTES / 4);
                    int g_offset_s = v_pass * 32 + col_part * 16;
                    inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
                }
            }

            flash::wait_buffer_data_arrived<false>(V_LOAD_REQUESTS);

            lds_stage_id ^= 1;

            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);

            flash::wait_lds_data_arrived<false>(1);
            int p_i = total_loop - 1;
            {
                int min_tile_nk = 0;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
            flash::wait_lds_data_arrived<false>(0);
            {
                int min_tile_nk = 1;
                int pv_tile_id = v_pass * 2 + min_tile_nk;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                        p_reg[p_i / 2][p_i % 2].f16x4,
                        v_reg[min_tile_nk].f16x4[min_tile_n],
                        pv_reg[pv_tile_id][min_tile_n].f32);
                }
            }
        }

        flash::wait_buffer_data_arrived<false>(0);

        lds_stage_id ^= 1;
        {
            int v_lds_load_offset = v_lds_base + warp_id * WARP_V_BYTES + lds_stage_id * STAGE_BYTES;
            DS_READ_MATRIX_32X32_B16(v_lds_load_offset, v_reg[0].f16, v_reg[1].f16, false);
        }

        flash::wait_lds_data_arrived<false>(1);

        // if (v_pass == 1) {
        //     int abc[1];
        //     int index_topk_qk = flash::msa128_nonneg_index(
        //         index_ptr[(((n_loop_real + 1) % 4) * 64)]);
        //     int offset_m = index_topk_qk * seqlen_k_stride;
        //     auto g_abc = (reinterpret_cast<uint64_t>(k_faker + offset_m));
        //     inline_s_load_dword(abc[0], g_abc, 0);
        // }

        {
            int min_tile_nk = 0;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[1][1].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
        flash::wait_lds_data_arrived<false>(0);
        {
            int min_tile_nk = 1;
            int pv_tile_id = v_pass * 2 + min_tile_nk;
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                pv_reg[pv_tile_id][min_tile_n].f32 = mmac_4interleave<Element, ElementAccum>(
                    p_reg[1][1].f16x4,
                    v_reg[min_tile_nk].f16x4[min_tile_n],
                    pv_reg[pv_tile_id][min_tile_n].f32);
            }
        }
    }
}

template<bool DecodeCLoad, bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_msa128_decode_prefetch_v(
        Element* v_ptr_raw,
        Element* k_faker,
        vec4_uint k_ptr,
        vec4_uint v_ptr,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 16) * (kBlockK / 32)][2],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_q_stride,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int* index_ptr,
        int batch_stride,
        int page_block_size,
        int n_loop_real,
        int max_seq_q_offset=0,
        int max_seq_kv_offset=0) {

    static_assert (WARP_M == 16, "MSA128 decode h4 PV: WARP_M must be 16");
    static_assert (kHeadDimV == 128, "MSA128 decode h4 PV: kHeadDimV must be 128");

    constexpr int ELEMENT_BYTES = sizeof(Element);
    constexpr int WARP_K = 16;
    constexpr int TILE_N = 64;
    constexpr int STAGE_ELEMS = WARP_K * TILE_N;
    constexpr int STAGE_BYTES = STAGE_ELEMS * ELEMENT_BYTES;
    constexpr int WARP_V_BYTES = 2 * STAGE_BYTES;
    constexpr int V_LOAD_REQUESTS = 2;

    int v_lds_base = reinterpret_cast<size_t>(v_lds);
    int tid = threadIdx.x % 64;
    union_vec4_f16x2<Element> v_reg[2];

    int index_topk[4];
    index_topk[0] = flash::msa128_nonneg_index(
        index_ptr[(n_loop_real * 64) + 0 * 16 + (tid / 4)]);

    int g_offset_v = tid % 4 * 4 + index_topk[0] * seqlen_v_stride * ELEMENT_BYTES / 4;
    #pragma unroll
    for (int col_part = 0; col_part < 2; ++col_part) {
        int lds_offset = __builtin_amdgcn_readfirstlane(
            warp_id * (WARP_V_BYTES / 4) + col_part * 32 * 16 * ELEMENT_BYTES / 4);
        int g_offset_s = 0 * 32 + col_part * 16;
        inline_buffer_load_dwordx4_lds(v_lds, v_ptr, lds_offset, g_offset_s, g_offset_v);
    }

}
