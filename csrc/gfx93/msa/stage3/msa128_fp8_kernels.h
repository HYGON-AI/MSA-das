#pragma once

// MSA128 Stage3 FP8 kernels (64:4 only). Parallel to flash_fwd_b16_mla.h.
// Include after flash_fwd_b16_mla.h: softmax and epilogue stay in the BF16 file.
// K/V use MLS inside mla_msa_fp8_h4bt_n32.h. The buffer_load below is indices only.

namespace flash {

#include "gfx93/msa/stage3/msa128_fp8_h4bt_n32.h"
#include "gfx93/msa/stage3/msa128_fp8_h4bt_n32_v2.h"

template<bool NeedIndexGuard, int GroupsPerTile, typename Params>
__device__ __forceinline__ int msa128_decode_groups(
        const Params& params, const int* ids, int batch, int query,
        int first, int last, Msa128Fp8GroupMeta& meta) {
    if constexpr (msa128_page_input<Params>) {
        msa128_page_group(params, ids, batch, query, first, last, meta.idx0, meta.n_valid);
        meta.group_base = first;
        meta.full_mask = __ballot(meta.n_valid == 32);
        // Only drop the empty suffix. PV still prefetches the next K tile
        // across empty groups inside this partition.
        const unsigned long long live = __ballot(meta.n_valid != 0);
        const int groups = live ? 64 - __clzll(live) : 0;
        return first + (groups + GroupsPerTile - 1) / GroupsPerTile * GroupsPerTile;
    } else {
        msa128_fp8_build_group_meta<NeedIndexGuard>(ids, params.seqlen_k, first, last - first, meta);
        return last;
    }
}

// FP8 64:4 prefill. Copied from msa_prefill_nopage_64_h4bt_n32_ss.
// Q/K/V are e4m3 bytes; O is Kernel_traits::Element (bf16). 64:1 is not this kernel.
template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, typename Params>
__global__ void __launch_bounds__(512, 1) msa_prefill_nopage_64_h4bt_n32_fp8(const Params params) {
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
    (void)WARP_N;

    {
        const int bidb = blockIdx.z;
        const int kv_head = blockIdx.y;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;

        const int tokens_per_cta = kBlockM / params.ngroups;
        const int token_raw = m_block * tokens_per_cta + warp_id;
        const int s_q_total = params.seqlen_q / (params.ngroups * params.h_k);
        if (s_q_total <= 0) return;
        const bool warp_active = (token_raw < s_q_total);
        const int token_of_warp = warp_active ? token_raw : (s_q_total - 1);

        extern __shared__ Element smem[];
        int8_t* kv_lds = reinterpret_cast<int8_t*>(smem);
        // Element is bf16, so +8*1024 elements = 16KB. PV's 2-stage group
        // buffer occupies that 16KB; index follows it.
        int* index_lds = reinterpret_cast<int*>(smem + 8 * 1024);

        constexpr int real_topk = 2048;
        const int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + token_of_warp * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        const int q_head_start_of_warp = kv_head * params.ngroups;
        int row_offset_q_of_warp   = bidb * int64_t(params.q_batch_stride)
                                   + token_of_warp * int64_t(params.q_token_stride)
                                   + q_head_start_of_warp * int64_t(params.q_head_stride);

        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        uint64_t q_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.q_ptr) + static_cast<uint64_t>(row_offset_q_of_warp));
        uint64_t k_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.k_ptr) + static_cast<uint64_t>(row_offset_k));
        uint64_t v_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.v_ptr) + static_cast<uint64_t>(row_offset_v));

        auto index_ptr_buffer = prepare_for_buffer_load<kHeadDim, int>(reinterpret_cast<int*>(index_ptr));

        int tid = threadIdx.x % 64;

        float q_scale = params.scales_q_ptr ? params.scales_q_ptr[0] : 1.f;
        float k_scale = params.scales_k_ptr ? params.scales_k_ptr[0] : 1.f;
        float v_scale = params.scales_v_ptr ? params.scales_v_ptr[0] : 1.f;
        float p_scale = params.scales_p_ptr ? params.scales_p_ptr[0] : 1.f;
        const float scale_softmax_log2 = params.scale_softmax_log2 * q_scale * k_scale;
        const float scale_softmax = params.scale_softmax * q_scale * k_scale;
        const float o_scale = (p_scale == 0.f) ? 0.f : (v_scale / p_scale);

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 32)][2];
        {
            scores_max[0].f32[0] = -INFINITY;
            scores_sum[0].f32[0] = 0;
            #pragma unroll
            for (int i = 0; i < (kHeadDimV / 32); ++i) {
                #pragma unroll
                for (int md = 0; md < 2; ++md) {
                    acc_o[i][md].f32[0] = 0;
                    acc_o[i][md].f32[1] = 0;
                    acc_o[i][md].f32[2] = 0;
                    acc_o[i][md].f32[3] = 0;
                }
            }
        }

        union_vec16_fp8 q_reg[2];
        msa128_fp8_prefetch_q<ElementAccum>(q_addr, kv_lds, q_reg, warp_id, seqlen_q_stride);

        constexpr int N_ITERS_PER_PREFETCH = 256 / kBlockN;
        for (int n_block_loop = 0; n_block_loop < n_block_max; ++n_block_loop) {
            if ((n_block_loop % N_ITERS_PER_PREFETCH) == 0) {
                int lds_offset = __builtin_amdgcn_readfirstlane(warp_id * 256);
                int g_offset_s = n_block_loop * kBlockN;
                int g_offset_v = tid * 4;
                // Indices are a flat int32 list. K/V matrices are MLS in the gemm helpers.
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
            int* index_warp = index_lds + warp_id * 256;

            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            qk_gemm_msa128_h4bt_n32_fp8<kHeadDim, kBlockN, WARP_M, ElementAccum>(
                k_addr, kv_lds, q_reg, s_reg, warp_id, seqlen_k_stride,
                index_lds, n_loop_local);

            // Check_inf=true: all-masked rows keep P=0 / O=0 instead of (-inf)-(-inf)=NaN.
            // Sparse causal is already encoded as index=-1; do not use Is_causal here.
            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(
                s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

            msa128_fp8_p8 p8_reg[kBlockN / 32];
            msa128_fp8_pack_p<kBlockN, ElementAccum>(p8_reg, s_reg, p_scale);

            pv_gemm_msa128_h4bt_n32_fp8<kHeadDimV, kBlockN, WARP_M, ElementAccum>(
                v_addr, k_addr, kv_lds, p8_reg, acc_o, warp_id,
                seqlen_k_stride, seqlen_v_stride, index_warp, n_loop_local);
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, scale_softmax, 0);
        msa128_fp8_apply_o_scale<ElementAccum>(acc_o, o_scale);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;

        const int row_offset_o_token = bidb * int64_t(params.o_batch_stride)
                                     + token_of_warp * int64_t(params.o_row_stride);
        const int row_offset_lse_token = bidb * params.seqlen_q
                                       + token_of_warp * (params.ngroups * params.h_k);
        if (warp_active && lane_id < WARP_M && params.scores_max_ptr != nullptr) {
            const int head = kv_head * WARP_M + lane_id;
            params.scores_max_ptr[row_offset_lse_token + head] = scores_max[0].f32[0] * scale_softmax;
        }
        if (warp_active && params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, /*Is_even_MN=*/true, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(
                lse, params.softmax_lse_ptr, row_offset_lse_token, kv_head, lane_id, 0, kBlockM);
        }
        if (warp_active) {
            Element* o_ptr_token = reinterpret_cast<Element*>(params.o_ptr) + row_offset_o_token;
            msa128_fp8_store_output<kHeadDimV, Element, ElementAccum>(
                o_ptr_token, acc_o, kv_head, lane_id, seqlen_o_stride);
        }
    }
#endif
}

// FP8 64:4 prefill v2. Same math and CTA mapping as v1 (1 kv_head x 4 tokens,
// one warp per token); the K/V load schedule is the ring pipeline in
// mla_msa_fp8_h4bt_n32_v2.h. Dynamic LDS = 4 warps * N_SLOTS * 2KB.
template<typename Kernel_traits, bool Is_causal, bool NeedIndexGuard, int N_SLOTS,
         typename Params, bool SharePageBase = false>
__global__ void __launch_bounds__(256, 1) msa_prefill_nopage_64_h4bt_n32_fp8_v2(const Params params) {
#if defined(__gfx938__)
    using Element           = typename Kernel_traits::Element;
    using ElementAccum      = typename Kernel_traits::ElementAccum;
    constexpr int kBlockM   = Kernel_traits::kBlockM;
    constexpr int kBlockN   = Kernel_traits::kBlockN;
    constexpr int kBlockK   = Kernel_traits::kBlockK;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M    = Kernel_traits::kWaveM;
    static_assert(kBlockN == 128, "MSA128 FP8 prefill v2: kBlockN must be 128");
    static_assert(!SharePageBase || msa128_page_input<Params>);
    (void)Is_causal;  // Sparse causal is encoded as index=-1.
    {
        const int bidb = blockIdx.z;
        const int kv_head = blockIdx.y;
        const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int tokens_per_cta = kBlockM / params.ngroups;
        const int m_block = SharePageBase ? msa128_prefill_tile(params) : int(blockIdx.x);
        const int token_raw = m_block * tokens_per_cta + warp_id;
        const int s_q_total = params.seqlen_q / (params.ngroups * params.h_k);
        if (s_q_total <= 0) return;
        const bool warp_active = (token_raw < s_q_total);
        const int token_of_warp = warp_active ? token_raw : (s_q_total - 1);

        extern __shared__ int8_t msa_fp8_prefill_v2_smem[];

        const int* index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + token_of_warp * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;
        const int q_head_start_of_warp = kv_head * params.ngroups;
        const int64_t row_offset_q_of_warp = bidb * int64_t(params.q_batch_stride)
                                           + token_of_warp * int64_t(params.q_token_stride)
                                           + q_head_start_of_warp * int64_t(params.q_head_stride);
        const uint64_t q_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.q_ptr) + static_cast<uint64_t>(row_offset_q_of_warp));

        Msa128Fp8V2Stream<N_SLOTS> st;
        st.lds = msa_fp8_prefill_v2_smem;
        st.warp_lds_bytes = warp_id * N_SLOTS * Msa128Fp8V2Stream<N_SLOTS>::SLOT_BYTES;
        st.k_base = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(params.k_ptr)
                                  + static_cast<uint64_t>(kv_head * params.k_head_stride));
        st.v_base = VA_LIMIT_BITS(reinterpret_cast<uint64_t>(params.v_ptr)
                                  + static_cast<uint64_t>(kv_head * params.v_head_stride));
        st.k_stride = params.k_row_stride;
        st.v_stride = params.v_row_stride;
        if constexpr (msa128_page_input<Params>) {
            msa128_page_group(params, index_ptr, bidb, token_of_warp, 0, 64, st.meta_idx0, st.meta_nvalid);
        } else {
            msa128_fp8_v2_build_group_meta<NeedIndexGuard>(
                index_ptr, params.seqlen_k, st.meta_idx0, st.meta_nvalid);
        }

        float q_scale = params.scales_q_ptr ? params.scales_q_ptr[0] : 1.f;
        float k_scale = params.scales_k_ptr ? params.scales_k_ptr[0] : 1.f;
        float v_scale = params.scales_v_ptr ? params.scales_v_ptr[0] : 1.f;
        float p_scale = params.scales_p_ptr ? params.scales_p_ptr[0] : 1.f;
        const float scale_softmax_log2 = params.scale_softmax_log2 * q_scale * k_scale;
        const float scale_softmax = params.scale_softmax * q_scale * k_scale;
        const float o_scale = (p_scale == 0.f) ? 0.f : (v_scale / p_scale);

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 32)][2];
        scores_max[0].f32[0] = -INFINITY;
        scores_sum[0].f32[0] = 0;
        #pragma unroll
        for (int i = 0; i < (kHeadDimV / 32); ++i) {
            #pragma unroll
            for (int md = 0; md < 2; ++md) {
                acc_o[i][md].u64[0] = 0;
                acc_o[i][md].u64[1] = 0;
            }
        }

        // Q goes through slot 0 of this warp's ring, so it must land before the
        // K/V prologue refills that slot.
        union_vec16_fp8 q_reg[2];
        msa128_fp8_v2_prefetch_q(q_addr, msa_fp8_prefill_v2_smem, q_reg,
                                 st.warp_lds_bytes, params.q_head_stride);
        const unsigned long long live = __ballot(st.meta_nvalid != 0);
        // Only drop the empty suffix. Interior empty groups still run
        // the masked path, including the all-empty row's first tile.
        const int tiles = live ? (64 - __clzll(live) + 3) / 4 : 1;
        st.total_loads = tiles * Msa128Fp8V2Stream<N_SLOTS>::LOADS_PER_BLOCK;
        st.prologue();

        const unsigned long long full_groups = __ballot(st.meta_nvalid == 32);
        for (int n_block = 0; n_block < tiles; ++n_block) {
            const bool block_full = ((full_groups >> (4 * n_block)) & 0xfULL) == 0xfULL;
            BOOL_SWITCH(block_full, FullBlock, [&] {
                vec4_Accum<ElementAccum> s_reg[kBlockN / 32][2];
                qk_gemm_msa128_h4bt_n32_fp8_v2<
                    N_SLOTS, kBlockN, ElementAccum, FullBlock, SharePageBase>(
                    st, q_reg, s_reg, n_block);

                prefill_mla_softmax_rescale_o<
                    false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>,
                    kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(
                    s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

                msa128_fp8_p8 p8_reg[kBlockN / 32];
                msa128_fp8_pack_p<kBlockN, ElementAccum>(
                    p8_reg, s_reg, p_scale);

                pv_gemm_msa128_h4bt_n32_fp8_v2<
                    N_SLOTS, kBlockN, ElementAccum, FullBlock, SharePageBase>(
                    st, p8_reg, acc_o, n_block);
            });
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, false, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, scale_softmax, 0);
        msa128_fp8_apply_o_scale<ElementAccum>(acc_o, o_scale);

        constexpr bool Is_Interleave = true;
        const int lane_id = threadIdx.x & 63;
        const int row_offset_o_token = bidb * int64_t(params.o_batch_stride)
                                     + token_of_warp * int64_t(params.o_row_stride);
        const int row_offset_lse_token = bidb * params.seqlen_q
                                       + token_of_warp * (params.ngroups * params.h_k);
        if (warp_active && lane_id < WARP_M && params.scores_max_ptr != nullptr) {
            const int head = kv_head * WARP_M + lane_id;
            params.scores_max_ptr[row_offset_lse_token + head] =
                scores_max[0].f32[0] * scale_softmax;
        }
        if (warp_active && params.softmax_lse_ptr != nullptr) {
            prefill_mla_epilogue_store_lse<WARP_M, /*Is_even_MN=*/true, false, Is_Interleave, ElementAccum, vec_Accum<ElementAccum>, 1>(
                lse, params.softmax_lse_ptr, row_offset_lse_token, kv_head, lane_id, 0, kBlockM);
        }
        if (warp_active) {
            Element* o_ptr_token = reinterpret_cast<Element*>(params.o_ptr) + row_offset_o_token;
            msa128_fp8_store_output<kHeadDimV, Element, ElementAccum>(
                o_ptr_token, acc_o, kv_head, lane_id, params.o_head_stride);
        }
    }
#endif
}

// MSA128 decode 64:4 FP8 (num_splits==1). Mapping from msa_decode_nopage_64_h4; Q/K/V MLS b8.
// FourTokenCta picks the CTA shape: true = one kv_head x 4 tokens (prefill
// shape, grid (ceil(s_q/4), h_k, b)); false = one token x 4 kv_heads (original,
// grid (s_q, 1, b)). Everything after the prologue is shared.
template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, bool FourTokenCta, typename Params>
__global__ void __launch_bounds__(256, 1) msa_decode_nopage_64_h4_fp8(const Params params) {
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
    (void)WARP_N;

    {
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);

        int kv_head;
        int query_idx;
        bool warp_active;
        if constexpr (FourTokenCta) {
            // One CTA = one kv_head x 4 query tokens, one warp per token. Tail
            // warps clamp to the last token and are dropped at the store
            // instead of returning early, so all four warps keep their LDS
            // slot and the barrier-free main loop stays uniform.
            const int tokens_per_cta = kBlockM / params.ngroups;
            const int token_raw = blockIdx.x * tokens_per_cta + warp_id;
            const int s_q_total = params.seqlen_q / (params.ngroups * params.h_k);
            if (s_q_total <= 0) return;
            kv_head = blockIdx.y;
            warp_active = (token_raw < s_q_total);
            query_idx = warp_active ? token_raw : (s_q_total - 1);
        } else {
            // Original mapping: one CTA = one query token x 4 kv_heads, one warp
            // per kv_head. Kept for s_q not a multiple of tokens_per_cta, where
            // the 4-token shape would leave 3 of 4 warps idle.
            const int m_block = blockIdx.x;
            if (m_block * kBlockM >= params.seqlen_q) return;
            kv_head = warp_id;
            query_idx = m_block;
            warp_active = true;
        }

        extern __shared__ char msa_fp8_decode_smem[];
        int8_t* kv_lds = reinterpret_cast<int8_t*>(msa_fp8_decode_smem);

        constexpr int real_topk = 2048;
        const int n_block_max = real_topk / kBlockN;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;
        int seqlen_o_stride = params.o_head_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        const int q_head0 = kv_head * params.ngroups;
        int64_t row_offset_q = bidb * int64_t(params.q_batch_stride)
                         + query_idx * int64_t(params.q_token_stride)
                         + q_head0 * int64_t(params.q_head_stride);
        int row_offset_o = bidb * int64_t(params.o_batch_stride) + query_idx * int64_t(params.o_row_stride);
        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        uint64_t q_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.q_ptr) + static_cast<uint64_t>(row_offset_q));
        uint64_t k_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.k_ptr) + static_cast<uint64_t>(row_offset_k));
        uint64_t v_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.v_ptr) + static_cast<uint64_t>(row_offset_v));

        float q_scale = params.scales_q_ptr ? params.scales_q_ptr[0] : 1.f;
        float k_scale = params.scales_k_ptr ? params.scales_k_ptr[0] : 1.f;
        float v_scale = params.scales_v_ptr ? params.scales_v_ptr[0] : 1.f;
        float p_scale = params.scales_p_ptr ? params.scales_p_ptr[0] : 1.f;
        const float scale_softmax_log2 = params.scale_softmax_log2 * q_scale * k_scale;
        const float scale_softmax = params.scale_softmax * q_scale * k_scale;
        const float o_scale = (p_scale == 0.f) ? 0.f : (v_scale / p_scale);

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 32)][2];
        {
            scores_max[0].f32[0] = -INFINITY;
            scores_sum[0].f32[0] = 0;
            #pragma unroll
            for (int i = 0; i < (kHeadDimV / 32); ++i) {
                #pragma unroll
                for (int md = 0; md < 2; ++md) {
                    acc_o[i][md].f32[0] = 0;
                    acc_o[i][md].f32[1] = 0;
                    acc_o[i][md].f32[2] = 0;
                    acc_o[i][md].f32[3] = 0;
                }
            }
        }

        union_vec16_fp8 q_reg[2];
        msa128_fp8_prefetch_q<ElementAccum>(q_addr, kv_lds, q_reg, warp_id, seqlen_q_stride);

        // Same layout as the splitkv kernel: the whole topk window is one
        // partition, so group_base == 0 and group_count == real_topk/32 == 64,
        // exactly one wave of readlane-owned group metadata. The index window
        // no longer lives in LDS, so the 256-token refresh, its CTA barrier and
        // the +16KB smem carve-out are all gone.
        constexpr int N_GROUPS = kBlockN / 32;
        const int group_base = 0;
        Msa128Fp8GroupMeta meta;
        const int group_end = msa128_decode_groups<NeedIndexGuard, N_GROUPS>(
            params, index_ptr, bidb, query_idx, group_base, n_block_max * N_GROUPS, meta);

        for (int n_block_loop = 0; n_block_loop < group_end / N_GROUPS; ++n_block_loop) {
            BOOL_SWITCH(meta.tile_full<N_GROUPS>(n_block_loop), FullBlock, [&] {
                vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
                qk_gemm_msa128_h4bt_n32_fp8_meta<kHeadDim, kBlockN, WARP_M, ElementAccum, FullBlock>(
                    k_addr, v_addr, kv_lds, q_reg, s_reg, warp_id,
                    seqlen_k_stride, seqlen_v_stride, meta, n_block_loop);

                // QK has already issued the first V pair from its tail.
                // FP8 S columns are masked inside qk_gemm. The BF16 decode mask
                // uses a different column map and would clear the wrong lanes.
                prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(
                    s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

                msa128_fp8_p8 p8_reg[kBlockN / 32];
                msa128_fp8_pack_p<kBlockN, ElementAccum>(p8_reg, s_reg, p_scale);

                pv_gemm_msa128_h4bt_n32_fp8_meta<kHeadDimV, kBlockN, WARP_M, ElementAccum, FullBlock>(
                    v_addr, k_addr, kv_lds, p8_reg, acc_o, warp_id,
                    seqlen_k_stride, seqlen_v_stride, meta, n_block_loop, group_end);
            });
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, scale_softmax, 0);
        msa128_fp8_apply_o_scale<ElementAccum>(acc_o, o_scale);
        constexpr bool Is_Interleave = true;
        int lane_id = threadIdx.x & 63;

        // Internal LSE layout is [b, s_q, h_q].
        // The host transposes it to the public [b, h_q, s_q] layout.
        if (warp_active && params.softmax_lse_ptr != nullptr && (lane_id >> 4) == 0) {
            const int head = kv_head * 16 + (lane_id & 15);
            const int s_q = params.max_seqlen;
            const int h_q = params.ngroups * params.h_k;
            params.softmax_lse_ptr[(bidb * s_q + query_idx) * h_q + head] = lse[0].f32[0];
        }
        if (warp_active) {
            bhalf_t* o_ptr = reinterpret_cast<bhalf_t*>(params.o_ptr) + row_offset_o;
            msa128_fp8_store_output<kHeadDimV, bhalf_t, ElementAccum>(
                o_ptr, acc_o, kv_head, lane_id, seqlen_o_stride);
        }
    }
#endif
}

// MSA128 decode 64:4 FP8 splitkv. Same QK/PV as splits=1; the n loop is one
// partition (256-token aligned). Partial O is fp32 and already scaled by
// v_scale/p_scale. Combine is the existing BF16 kernel.
// FourTokenCta as above; it only changes which (token, kv_head, split) a warp
// owns. The oaccum / LSE addressing is already per-(token, head), so the
// partial-O layout and the combine kernel are identical either way. With
// FourTokenCta the grid is (ceil(s_q/4), h_k * num_splits, b).
template<typename Kernel_traits, bool Is_training, bool Is_dropout, bool Is_prefix, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Return_softmax, bool Is_MTP, int Layout, bool NeedIndexGuard, bool FourTokenCta, typename Params>
__global__ void __launch_bounds__(256, 1) msa_decode_nopage_64_h4_splitkv_fp8(const Params params) {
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
    (void)WARP_N;

    {
        const int bidb = blockIdx.z;
        int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);

        int split_id;
        int kv_head;
        int query_idx;
        bool warp_active;
        if constexpr (FourTokenCta) {
            // grid.y packs (split_id, kv_head) with kv_head fast-varying: the
            // h_k heads of one token are k_head_stride apart, so neighbouring
            // CTAs hit the same K/V rows. One scalar divide in the prologue.
            kv_head = blockIdx.y % params.h_k;
            split_id = blockIdx.y / params.h_k;
            const int tokens_per_cta = kBlockM / params.ngroups;
            const int token_raw = blockIdx.x * tokens_per_cta + warp_id;
            const int s_q_total = params.seqlen_q / (params.ngroups * params.h_k);
            if (s_q_total <= 0) return;
            warp_active = (token_raw < s_q_total);
            query_idx = warp_active ? token_raw : (s_q_total - 1);
        } else {
            // A split uses one four-head block or two two-head blocks.
            const int m_block = blockDim.x == 128 ? blockIdx.x / 2 : blockIdx.x;
            if (m_block * kBlockM >= params.seqlen_q) return;
            split_id = blockIdx.y;
            kv_head = warp_id + (blockDim.x == 128 ? (blockIdx.x % 2) * 2 : 0);
            query_idx = m_block;
            warp_active = true;
        }

        extern __shared__ char msa_fp8_decode_split_smem[];
        int8_t* kv_lds = reinterpret_cast<int8_t*>(msa_fp8_decode_split_smem);

        constexpr int real_topk = 2048;
        const int n_block_total = real_topk / kBlockN;
        const int tiles_per_split = params.partition_size / kBlockN;
        int n_block_min = split_id * tiles_per_split;
        int n_block_max = n_block_min + tiles_per_split;
        if (n_block_max > n_block_total) n_block_max = n_block_total;
        if (n_block_min > n_block_max) n_block_min = n_block_max;

        int seqlen_q_stride = params.q_head_stride;
        int seqlen_k_stride = params.k_row_stride;
        int seqlen_v_stride = params.v_row_stride;

        int *index_ptr = params.sparse_indices
            + bidb * params.sparse_indices_batch_stride
            + query_idx * params.sparse_indices_row_stride
            + kv_head * params.sparse_indices_head_stride;

        const int q_head0 = kv_head * params.ngroups;
        int64_t row_offset_q = bidb * int64_t(params.q_batch_stride)
                         + query_idx * int64_t(params.q_token_stride)
                         + q_head0 * int64_t(params.q_head_stride);
        int row_offset_k = kv_head * params.k_head_stride;
        int row_offset_v = kv_head * params.v_head_stride;

        uint64_t q_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.q_ptr) + static_cast<uint64_t>(row_offset_q));
        uint64_t k_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.k_ptr) + static_cast<uint64_t>(row_offset_k));
        uint64_t v_addr = VA_LIMIT_BITS(
            reinterpret_cast<uint64_t>(params.v_ptr) + static_cast<uint64_t>(row_offset_v));

        float q_scale = params.scales_q_ptr ? params.scales_q_ptr[0] : 1.f;
        float k_scale = params.scales_k_ptr ? params.scales_k_ptr[0] : 1.f;
        float v_scale = params.scales_v_ptr ? params.scales_v_ptr[0] : 1.f;
        float p_scale = params.scales_p_ptr ? params.scales_p_ptr[0] : 1.f;
        const float scale_softmax_log2 = params.scale_softmax_log2 * q_scale * k_scale;
        const float scale_softmax = params.scale_softmax * q_scale * k_scale;
        const float o_scale = (p_scale == 0.f) ? 0.f : (v_scale / p_scale);

        vec_Accum<ElementAccum> scores_max[WARP_M / 16];
        vec_Accum<ElementAccum> scores_sum[WARP_M / 16];
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 32)][2];
        {
            scores_max[0].f32[0] = -INFINITY;
            scores_sum[0].f32[0] = 0;
            #pragma unroll
            for (int i = 0; i < (kHeadDimV / 32); ++i) {
                #pragma unroll
                for (int md = 0; md < 2; ++md) {
                    acc_o[i][md].f32[0] = 0;
                    acc_o[i][md].f32[1] = 0;
                    acc_o[i][md].f32[2] = 0;
                    acc_o[i][md].f32[3] = 0;
                }
            }
        }

        union_vec16_fp8 q_reg[2];
        // Resolve a direct page map before staging Q. The token-index
        // path keeps Q first to overlap its LDS access with the scan.
        if constexpr (!msa128_page_input<Params>) {
            msa128_fp8_prefetch_q<ElementAccum>(q_addr, kv_lds, q_reg, warp_id, seqlen_q_stride);
        }

        // Group metadata for this partition only, built once into registers.
        // group_count <= 64 holds because n_block_max is clamped to
        // n_block_total: (n_block_total) * N_GROUPS == real_topk / 32 == 64.
        constexpr int N_GROUPS = kBlockN / 32;
        const int group_base = n_block_min * N_GROUPS;
        Msa128Fp8GroupMeta meta;
        const int group_end = msa128_decode_groups<NeedIndexGuard, N_GROUPS>(
            params, index_ptr, bidb, query_idx, group_base, n_block_max * N_GROUPS, meta);

        if constexpr (msa128_page_input<Params>) {
            msa128_fp8_prefetch_q<ElementAccum>(q_addr, kv_lds, q_reg, warp_id, seqlen_q_stride);
        }

        for (int n_block_loop = n_block_min; n_block_loop < group_end / N_GROUPS; ++n_block_loop) {
            BOOL_SWITCH(meta.tile_full<N_GROUPS>(n_block_loop), FullBlock, [&] {
                vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
                qk_gemm_msa128_h4bt_n32_fp8_meta<kHeadDim, kBlockN, WARP_M, ElementAccum, FullBlock>(
                    k_addr, v_addr, kv_lds, q_reg, s_reg, warp_id,
                    seqlen_k_stride, seqlen_v_stride, meta, n_block_loop);

                // QK has already issued the first V pair from its tail.
                prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(
                    s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

                msa128_fp8_p8 p8_reg[kBlockN / 32];
                msa128_fp8_pack_p<kBlockN, ElementAccum>(p8_reg, s_reg, p_scale);

                pv_gemm_msa128_h4bt_n32_fp8_meta<kHeadDimV, kBlockN, WARP_M, ElementAccum, FullBlock>(
                    v_addr, k_addr, kv_lds, p8_reg, acc_o, warp_id,
                    seqlen_k_stride, seqlen_v_stride, meta, n_block_loop, group_end);
            });
        }

        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, Is_dropout && Is_training, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, scale_softmax, 0);
        // Empty split: rescale leaves acc_o as NaN when sum==0 (inv_sum=1).
        // Combine needs -inf LSE and 0 O so that split drops out.
        if (!(scores_sum[0].f32[0] > 0.f)) {
            lse[0].f32[0] = -INFINITY;
            #pragma unroll
            for (int i = 0; i < (kHeadDimV / 32); ++i) {
                #pragma unroll
                for (int md = 0; md < 2; ++md) {
                    acc_o[i][md].f32[0] = 0;
                    acc_o[i][md].f32[1] = 0;
                    acc_o[i][md].f32[2] = 0;
                    acc_o[i][md].f32[3] = 0;
                }
            }
        }
        msa128_fp8_apply_o_scale<ElementAccum>(acc_o, o_scale);
        int lane_id = threadIdx.x & 63;

        const int64_t split_idx = int64_t(bidb) * params.num_splits + split_id;
        if (warp_active && params.softmax_lse_ptr != nullptr && (lane_id >> 4) == 0) {
            const int head = kv_head * 16 + (lane_id & 15);
            params.softmax_lse_ptr[split_idx * int64_t(params.max_seqlen) * kBlockM + query_idx * kBlockM + head] = lse[0].f32[0];
        }
        if (warp_active) {
            float* o_ptr = reinterpret_cast<float*>(params.oaccum_ptr)
                + (split_idx * int64_t(params.max_seqlen) + query_idx) * kBlockM * kHeadDimV;
            msa128_fp8_store_output_fp32<kHeadDimV, ElementAccum>(
                o_ptr, acc_o, kv_head, lane_id, kHeadDimV);
        }
    }
#endif
}

}  // namespace flash
