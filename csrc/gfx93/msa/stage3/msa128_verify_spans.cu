#include <type_traits>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstring>
#include <tuple>

#include <hip/hip_runtime.h>
#include "api/msa128_verify.h"
#include "msa128_stage3_dispatch.h"

// Each wave owns one KV head. Read pairs of 32-token groups directly from
// the span plan, then reduce the four waves' maxima for a per-token scale.
namespace flash::verify8 {
// Reproduce the non-fast-math FP32 divisions in the deployed dynamic quantizer.
__device__ __forceinline__ float quant_divide(float numerator, float denominator) {
    float scaled_den, scaled_num, reciprocal, residual, quotient;
    uint64_t scaling_flag;
    asm volatile(
        "v_div_scale_f32 %0, %5, %7, %7, %6\n\t"
        "v_div_scale_f32 %1, vcc, %6, %7, %6\n\t"
        "v_rcp_f32 %2, %0\n\t"
        "v_fma_f32 %3, -%0, %2, 1.0\n\t"
        "v_fmac_f32 %2, %3, %2\n\t"
        "v_mul_f32 %4, %1, %2\n\t"
        "v_fma_f32 %3, -%0, %4, %1\n\t"
        "v_fmac_f32 %4, %3, %2\n\t"
        "v_fma_f32 %0, -%0, %4, %1\n\t"
        "v_div_fmas_f32 %0, %0, %2, %4\n\t"
        "v_div_fixup_f32 %0, %0, %7, %6"
        : "=&v"(scaled_den), "=&v"(scaled_num), "=&v"(reciprocal),
          "=&v"(residual), "=&v"(quotient), "=&s"(scaling_flag)
        : "v"(numerator), "v"(denominator)
        : "vcc"
    );
    return scaled_den;
}

struct TokenGroup {
    int start;
    int count;
    unsigned int mask;
};

__device__ __forceinline__ TokenGroup token_group(int start, int count) {
    const unsigned int mask = count == 32 ? ~0u : ((1u << count) - 1u);
    return {count > 0 ? start : 0, count, mask};
}

__device__ __forceinline__ TokenGroup decode_group(const int4 span, int offset) {
    // The suffix base is unused and may be arbitrary for history-only spans.
    if (offset >= span.w) return token_group(0, 0);
    if (offset < span.y) {
        const int history_count = min(32, max(0, min(span.y, span.w) - offset));
        return token_group(span.x + offset, span.x >= 0 ? history_count : 0);
    }
    return token_group(span.z + offset, min(32, span.w - offset));
}

__device__ __forceinline__ int4 scalar_span(int4 span) {
    return make_int4(__builtin_hcu_readfirstlane(span.x),
                     __builtin_hcu_readfirstlane(span.y),
                     __builtin_hcu_readfirstlane(span.z),
                     __builtin_hcu_readfirstlane(span.w));
}

template<bool Full, int kHeadDim, int kBlockN, int WARP_M, typename ElementAccum>
__forceinline__ __device__ void qk_gemm_msa128_h4bt_n32_fp8_wave_local(
        uint64_t k_base,
        int8_t* k_lds,
        union_vec16_fp8 q_reg[2],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2],
        int warp_id,
        int seqlen_k_stride,
        const TokenGroup* groups) {
    static_assert(WARP_M == 16, "MSA128 h4bt n32_fp8 QK: WARP_M must be 16");
    static_assert(kHeadDim == 128, "MSA128 h4bt n32_fp8 QK: kHeadDim must be 128");
    static_assert(kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_fp8 QK: kBlockN must be 64 or 128");
    constexpr int N_GROUPS = kBlockN / 32;
    constexpr int SLOT_BYTES = 32 * 64;
    constexpr int INDEX_H_STRIDE = 256;

    __builtin_hcu_sched_barrier(0);
    for (int ii = 0; ii < N_GROUPS; ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            s_reg[ii][jj].u64[0] = 0;
            s_reg[ii][jj].u64[1] = 0;
        }
    }
    __builtin_hcu_sched_barrier(0);

    int tid = threadIdx.x % 64;
    int k_lds_base = static_cast<int>(reinterpret_cast<size_t>(k_lds));
    int slot_bytes = warp_id * SLOT_BYTES;

    auto mma_half = [&](int i_group, int q_half, int stage) {
        union_vec16_fp8 k_regs[2];
        int k_lds_load = k_lds_base + slot_bytes + stage * 4 * SLOT_BYTES;
        DS_READ_MATRIX_64x16_B8(k_lds_load,        k_regs[0].i32x4, true)
        DS_READ_MATRIX_64x16_B8(k_lds_load + 1024, k_regs[1].i32x4, true)
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            flash::wait_lds_data_arrived<false>(1 - n);
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                s_reg[i_group][n].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                    q_reg[q_half].i8x8[kk],
                    k_regs[n].i8x8[kk],
                    s_reg[i_group][n].f32);
            }
        }
    };

    #pragma unroll
    for (int i = N_GROUPS - 1; i >= 0; i--) {
        const int idx0 = groups[i].start;
        const int n_valid = Full ? 32 : groups[i].count;
        const int nm_filter = (n_valid == 0) ? 0 : inline_min_max<0, 32>(32 - n_valid);

        if constexpr (Full) {
            __builtin_hcu_wave_barrier();
            msa128_fp8_issue_kv_mls(k_lds, k_base, seqlen_k_stride, idx0, 0,
                                    slot_bytes, 0, 0x40000u);
            msa128_fp8_issue_kv_mls(k_lds, k_base, seqlen_k_stride, idx0, 64,
                                    slot_bytes + 4 * SLOT_BYTES, 0, 0x40000u);
            flash::wait_buffer_data_arrived<false>(1);
            mma_half(i, 0, 0);
            flash::wait_buffer_data_arrived<false>(0);
            mma_half(i, 1, 1);
        } else {
        __builtin_hcu_wave_barrier();
        msa128_fp8_issue_kv_mls(k_lds, k_base, seqlen_k_stride, idx0, /*dim_off=*/0,
                                slot_bytes, nm_filter, /*K rearrange*/0x40000u);
        flash::wait_buffer_data_arrived<false>(0);
        mma_half(i, 0, 0);

        __builtin_hcu_wave_barrier();
        msa128_fp8_issue_kv_mls(k_lds, k_base, seqlen_k_stride, idx0, /*dim_off=*/64,
                                slot_bytes, nm_filter, 0x40000u);
        flash::wait_buffer_data_arrived<false>(0);
        mma_half(i, 1, 0);
        }
    }

    if constexpr (!Full) {
        const int col_idx_offset = (tid >> 4) * 8;
        #pragma unroll
        for (int ni = 0; ni < N_GROUPS; ++ni) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                const int col_idx_base = col_idx_offset + min_tile_n * 4;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = col_idx_base + vec_idx;
                    if (((groups[ni].mask >> col_idx) & 1u) == 0) {
                        s_reg[ni][min_tile_n].f32[vec_idx] = -INFINITY;
                    }
                }
            }
        }
    }
}


template<bool Full, int kHeadDimV, int kBlockN, int WARP_M, typename ElementAccum>
__forceinline__ __device__ void pv_gemm_msa128_h4bt_n32_fp8_wave_local(
        uint64_t v_base,
        uint64_t k_base,
        int8_t* v_lds,
        msa128_fp8_p8 p8_reg[(kBlockN / 32)],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / 32)][2],
        int warp_id,
        int seqlen_k_stride,
        int seqlen_v_stride,
        const TokenGroup* groups) {
    static_assert(WARP_M == 16, "MSA128 h4bt n32_fp8 PV: WARP_M must be 16");
    static_assert(kHeadDimV == 128, "MSA128 h4bt n32_fp8 PV: kHeadDimV must be 128");
    static_assert(kBlockN == 64 || kBlockN == 128, "MSA128 h4bt n32_fp8 PV: kBlockN must be 64 or 128");
    constexpr int N_GROUPS = kBlockN / 32;
    constexpr int SLOT_BYTES = 32 * 64;
    constexpr int STAGE_BYTES = 4 * SLOT_BYTES;
    constexpr int N_BLOCKS_IN_INDEX_SLOT = 256 / kBlockN;

    int v_lds_base = static_cast<int>(reinterpret_cast<size_t>(v_lds));

    auto mma_group = [&](int g, int v_pass, int stage_id) {
        // Empty tiles may load arbitrary unused KV bytes (including NaNs).
        // The branch is uniform within each wave and skips no CTA barriers.
        // Do not accumulate 0 * NaN into otherwise valid output rows.
        if (!Full && groups[g].count == 0) return;
        union_vec16_fp8 v_regs[2];
        int lds_load = v_lds_base + stage_id * STAGE_BYTES + warp_id * SLOT_BYTES;
        DS_READ_MATRIX_32x32_B8_ALT2(lds_load,      v_regs[0].i32x4, false)
        DS_READ_MATRIX_32x32_B8_ALT2(lds_load + 32, v_regs[1].i32x4, false)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            flash::wait_lds_data_arrived<false>(1 - t);
            #pragma unroll
            for (int md = 0; md < 2; ++md) {
                msa128_fp8_p8 vb;
                vb.i32[0] = v_regs[t].i32[md * 2 + 0];
                vb.i32[1] = v_regs[t].i32[md * 2 + 1];
                int pv_tile = v_pass * 2 + t;
                pv_reg[pv_tile][md].f32 = mmac_4interleave_b8<int8_t, ElementAccum>(
                    p8_reg[g].i8x8, vb.i8x8, pv_reg[pv_tile][md].f32);
            }
        }
    };

    #pragma unroll
    for (int v_pass = 0; v_pass < 2; ++v_pass) {
        const int dim_off = v_pass * 64;
        int stage_id = 0;
        {
            const int idx0 = groups[0].start;
            const int n_valid = Full ? 32 : groups[0].count;
            const int nm_filter = (n_valid == 0) ? 0 : inline_min_max<0, 32>(32 - n_valid);
            __builtin_hcu_wave_barrier();
            msa128_fp8_issue_kv_mls(v_lds, v_base, seqlen_v_stride, idx0, dim_off,
                                    stage_id * STAGE_BYTES + warp_id * SLOT_BYTES,
                                    nm_filter, /*V rearrange*/0x20000u);
        }

        for (int g = 1; g < N_GROUPS; ++g) {
            stage_id ^= 1;
            {
                        const int idx0 = groups[g].start;
                const int n_valid = Full ? 32 : groups[g].count;
                const int nm_filter = (n_valid == 0) ? 0 : inline_min_max<0, 32>(32 - n_valid);
                __builtin_hcu_wave_barrier();
                msa128_fp8_issue_kv_mls(v_lds, v_base, seqlen_v_stride, idx0, dim_off,
                                        stage_id * STAGE_BYTES + warp_id * SLOT_BYTES,
                                        nm_filter, 0x20000u);
            }
            flash::wait_buffer_data_arrived<false>(1);
            stage_id ^= 1;
            mma_group(g - 1, v_pass, stage_id);
            stage_id ^= 1;
        }

        flash::wait_buffer_data_arrived<false>(0);
        mma_group(N_GROUPS - 1, v_pass, stage_id);
    }
}


template<typename Kernel_traits, typename Params>
__global__ void __launch_bounds__(256, 1) msa_decode_compact_pages_gfx938(const Params params) {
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
        const int warp_id = __builtin_hcu_readfirstlane(warp_id_vec);
        const int m_block = blockIdx.x;

        const int actual_seqlen_q = params.seqlen_q;
        if (m_block * kBlockM >= actual_seqlen_q) return;

        extern __shared__ char msa_fp8_decode_smem[];
        int8_t* kv_lds = reinterpret_cast<int8_t*>(msa_fp8_decode_smem);

        const int query_idx = m_block;
        const int kv_head = warp_id;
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
        int row_offset_q = bidb * int64_t(params.q_batch_stride)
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

        const auto* descriptors = reinterpret_cast<const int4*>(index_ptr);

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

        static_assert(kBlockN == 64, "one iteration handles half a page");
        auto consume = [&](const TokenGroup* groups, auto full_page) {
            vec4_Accum<ElementAccum> s_reg[(WARP_M / 16) * (kBlockN / 32)][2];
            qk_gemm_msa128_h4bt_n32_fp8_wave_local<decltype(full_page)::value, kHeadDim, kBlockN, WARP_M, ElementAccum>(
                k_addr, kv_lds, q_reg, s_reg, warp_id, seqlen_k_stride,
                groups);

            // FP8 S columns are masked inside qk_gemm. The BF16 decode mask
            // uses a different column map and would clear the wrong lanes.
            prefill_mla_softmax_rescale_o<false, true, vec4_Accum<ElementAccum>, vec_Accum<ElementAccum>, kHeadDimV, kBlockK, WARP_M, kBlockN, 1>(
                s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

            msa128_fp8_p8 p8_reg[kBlockN / 32];
            msa128_fp8_pack_p<kBlockN, ElementAccum>(p8_reg, s_reg, p_scale);

            pv_gemm_msa128_h4bt_n32_fp8_wave_local<decltype(full_page)::value, kHeadDimV, kBlockN, WARP_M, ElementAccum>(
                v_addr, k_addr, kv_lds, p8_reg, acc_o, warp_id,
                seqlen_k_stride, seqlen_v_stride, groups);
        };
        for (int p = 0; p < n_block_max / 2; ++p) {
            // (history base, history length, shifted suffix base, total length)
            // The shifted suffix base can be negative for a page crossing the prefix.
            int4 span = scalar_span(descriptors[p]);
            if (span.y < 0 || span.w < span.y || span.w > 128 ||
                (span.x >= 0 && span.x > params.seqlen_k - span.y) ||
                (span.w > span.y && (span.z < -span.y || span.z > params.seqlen_k - span.w))) {
                span = make_int4(-1, 0, 0, 0);
            }
            if (span.x >= 0 && span.y == 128 && span.w == 128) {
                const TokenGroup first[2] = {{span.x,32,~0u}, {span.x+32,32,~0u}};
                const TokenGroup second[2] = {{span.x+64,32,~0u}, {span.x+96,32,~0u}};
                consume(first, std::true_type{});
                consume(second, std::true_type{});
            } else {
                const TokenGroup first[2] = {decode_group(span, 0), decode_group(span, 32)};
                const TokenGroup second[2] = {decode_group(span, 64), decode_group(span, 96)};
                consume(first, std::false_type{});
                consume(second, std::false_type{});
                // When the boundary falls within a 32-token group, the history
                // and verify suffix live at different physical addresses.
                const int history_remainder = span.y % 32;
                if (history_remainder && span.w > span.y) {
                    const int count = min(32 - history_remainder, span.w - span.y);
                    const TokenGroup continuation[2] = {
                        token_group(span.z + span.y, count), token_group(0, 0)
                    };
                    consume(continuation, std::false_type{});
                }
            }
        }


        vec_Accum<ElementAccum> lse[WARP_M / 16];
        prefill_mla_epilugue_rescale_acco<WARP_M, kBlockK, kHeadDimV, false, ElementAccum, vec_Accum<ElementAccum>, 1>(
            acc_o, lse, scores_max, scores_sum, scale_softmax, 0);
        msa128_fp8_apply_o_scale<ElementAccum>(acc_o, o_scale);
        // Quantize the BF16-rounded attention result across all 64 heads of a query.
        // The four head waves share only four maxima and one broadcast scalar.
        auto* head_maxima = reinterpret_cast<float*>(msa_fp8_decode_smem + 20 * 1024);
        vec2_bf16 rounded[4][4];
        float max_abs = 0.0f;
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                rounded[tile][i] = DownCastPairNoPack<ElementAccum, bhalf_t>(
                    acc_o[tile][0].f32[i], acc_o[tile][1].f32[i]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t bits = rounded[tile][i >> 1][i & 1];
                max_abs = fmaxf(max_abs, fabsf(__uint_as_float(uint32_t(bits) << 16)));
            }
        }
        #pragma unroll
        for (int dist = 32; dist != 0; dist >>= 1)
            max_abs = fmaxf(max_abs, __shfl_xor(max_abs, dist, 64));
        const int lane = threadIdx.x & 63;
        if (lane == 0) head_maxima[kv_head] = max_abs;
        __syncthreads();
        if (threadIdx.x == 0) {
            head_maxima[4] = fmaxf(fmaxf(head_maxima[0], head_maxima[1]),
                                fmaxf(head_maxima[2], head_maxima[3]));
            params.softmax_lse_ptr[bidb * 8 + query_idx] =
                quant_divide(head_maxima[4], 127.0f);
            head_maxima[5] = head_maxima[4] == 0.0f ? 0.0f :
                quant_divide(127.0f, head_maxima[4]);
        }
        __syncthreads();
        const float inv = head_maxima[5];
        const int head_id = kv_head * 16 + (lane & 15);
        const int dim_offset = (lane >> 4) * 8;
        auto* output = reinterpret_cast<int8_t*>(params.o_ptr) + row_offset_o + head_id * 128;
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            vec8_Element<int8_t> packed;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t bits = rounded[tile][i >> 1][i & 1];
                const float value = __uint_as_float(uint32_t(bits) << 16);
                const float rn = nearbyintf(value * inv);
                packed[i] = static_cast<int8_t>(fminf(fmaxf(rn, -128.0f), 127.0f));
            }
            *reinterpret_cast<vec8_Element<int8_t>*>(output + tile * 32 + dim_offset) = packed;
        }
    }
#endif
}


}  // namespace flash::verify8

std::tuple<at::Tensor, at::Tensor> msa128::verify8_spans_int8(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& spans, const at::Tensor& scale,
    const std::optional<at::Tensor>& p_scale) {
    TORCH_CHECK(q.dim() == 4 && q.size(0) > 0 && q.size(0) <= 32767, "invalid Verify8 batch");
    const int b = q.size(0);
    TORCH_CHECK(q.is_cuda() && q.sizes() == at::IntArrayRef({b, 8, 64, 128}), "expected VERIFY8 Q");
    TORCH_CHECK(k.dim() == 4 && k.sizes() == at::IntArrayRef({k.size(0), 128, 4, 128}) &&
                k.sizes() == v.sizes() && k.size(0) > 0 && k.size(0) <= 8192, "expected 128-token KV pages");
    TORCH_CHECK(spans.sizes() == at::IntArrayRef({b, 8, 4, 64}) && spans.scalar_type() == at::kInt,
                "expected 16 compact int4 entries per KV head");
    for (const auto& tensor : {q, k, v, spans, scale}) {
        TORCH_CHECK(tensor.device() == q.device() && tensor.is_contiguous(), "input device/layout mismatch");
    }
    TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn && k.scalar_type() == q.scalar_type() &&
                v.scalar_type() == q.scalar_type() && scale.scalar_type() == at::kFloat &&
                scale.numel() == 1, "expected FP8 data with a scalar FP32 scale");
    if (p_scale) {
        TORCH_CHECK(p_scale->device() == q.device() && p_scale->scalar_type() == at::kFloat &&
                    p_scale->numel() == 1 && p_scale->is_contiguous(),
                    "expected p_scale to be a scalar FP32 tensor on the Q device");
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(spans.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(q.data_ptr()) % 128 == 0 &&
                reinterpret_cast<uintptr_t>(k.data_ptr()) % 128 == 0 &&
                reinterpret_cast<uintptr_t>(v.data_ptr()) % 128 == 0, "unaligned Verify8 storage");
    c10::cuda::CUDAGuard device_guard(q.device());
    TORCH_CHECK(std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName).rfind("gfx938", 0) == 0,
                "Verify8 compact decode requires gfx938");
    auto out = at::empty(q.sizes(), q.options().dtype(at::kChar));
    auto output_scale = at::empty({b * 8, 1}, q.options().dtype(at::kFloat));

    Flash_fwd_mla_params_dsa params{};
    params.layout = 1;
    params.b = b;
    params.h = params.h_k = 4;
    params.h_h_k_ratio = params.mtp = 1;
    params.ngroups = 16;
    params.topk = 2048;
    params.d = params.d_v = 128;
    params.scale_softmax = 1.0f / std::sqrt(128.0f);
    params.scale_softmax_log2 = params.scale_softmax * 1.44269504f;
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.o_ptr = out.data_ptr();
    params.sparse_indices = spans.data_ptr<int>();
    params.softmax_lse_ptr = output_scale.data_ptr<float>();
    params.page_block_size = 128;
    params.q_batch_stride = q.stride(0);
    params.q_token_stride = q.stride(1);
    params.q_head_stride = params.q_row_stride = 128;
    params.k_batch_stride = params.v_batch_stride = k.stride(0);
    params.k_row_stride = params.v_row_stride = k.stride(1);
    params.k_head_stride = params.v_head_stride = 128;
    params.sparse_indices_batch_stride = spans.stride(0);
    params.sparse_indices_row_stride = spans.stride(1);
    params.sparse_indices_head_stride = spans.stride(2);
    params.sparse_indices_topk_stride = 1;
    params.o_batch_stride = out.stride(0);
    params.o_row_stride = out.stride(1);
    params.o_head_stride = 128;
    params.seqlen_q = 8 * 64;
    params.seqlen_k = k.size(0) * 128;
    params.max_seqlen = 8;
    params.is_e4m3 = true;
    params.scales_q_ptr = params.scales_k_ptr = params.scales_v_ptr = scale.data_ptr<float>();
    // A small Q/K/V descale can round even the largest probability to FP8 zero.
    // The device uses unit probability scale when this pointer is null.
    params.scales_p_ptr = p_scale ? p_scale->data_ptr<float>() : nullptr;
    params.seqlenq_ngroups_swapped = true;
    params.num_splits = params.num_sm_parts = 1;
    params.partition_size = 2048;
    using Bf16 = hytlass::bfloat16_t;
    using Traits = Flash_fwd_kernel_traits<128, 128, 64, 64, 32, 16, 64, 2, false, false, Bf16, Bf16>;
    auto stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());
    flash::verify8::msa_decode_compact_pages_gfx938<Traits, Flash_fwd_mla_params_dsa>
        <<<dim3(8, 1, b), 256, 21 * 1024, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, output_scale};
}
