#pragma once

// MSA 128/128 Stage3 dispatch: (phase, dtype) -> kernel + tile.
//
// Self-contained replacement for the run_msa128_* helpers that live inside
// dsa_mls/dispatch.h upstream, so the DSA dispatcher stays untouched.
// Only MSA names are visible from here; DSA keeps its own routing.

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <hip/hip_runtime.h>

#include "gfx93/prefill/sparse/dsa_mls/legacy/include/flash.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/kernel_traits.h"
#include "gfx93/prefill/sparse/dsa_mls/legacy/include/static_switch.h"

#include "gfx93/msa/stage3/msa128_page_lookup.h"
#include "gfx93/msa/stage3/msa128_kernels_bf16.h"
#include "gfx93/msa/stage3/msa128_fp8_kernels.h"

namespace msa128::stage3 {

// The 21 KiB Prefill budget caps a CU at three resident CTAs.
// Decode and FP8 Prefill variants set their LDS size at the launch site.
static constexpr int kMsaSmemBytes = 21 * 1024;


template<typename T>
static inline void run_msa128_prefill_nopage_64_dispatch(Flash_fwd_mla_params_dsa& params, hipStream_t stream) {
    constexpr int Headdim = 128;
    constexpr int HeaddimV = 128;
    constexpr int kBlockM = 64;
    constexpr int kBlockN = 64;
    constexpr int WARP_M = 16;

    // grid(b,h/16,s*16/M)

    dim3 dimBlock;
    dimBlock.x = std::min((kBlockM / WARP_M) * 64, 1024);
    dimBlock.y = 1;
    dimBlock.z = 1;

    dim3 dimGrid;
    dimGrid.x = (params.seqlen_q + kBlockM - 1) / kBlockM;
    dimGrid.y = 1;
    dimGrid.z = params.b;

    using Kernel_traits = Flash_fwd_kernel_traits<
        Headdim, HeaddimV, kBlockM, kBlockN, 32, WARP_M, 64, 2,
        false, false, T, T>;

    constexpr bool Is_dropout = false;
    constexpr bool IsEvenMNConst = false;

    if (params.num_splits != 0) {
        if (params.h_k != 4) {
            throw std::runtime_error("MSA128 splitkv currently only supports 64:4 (h_k == 4)");
        }
        if (params.topk != 2048) {
            throw std::runtime_error("MSA128 decode currently only supports topk == 2048");
        }
        if (params.num_splits != 1 && params.num_splits != 2 && params.num_splits != 4 &&
            params.num_splits != 8 && params.num_splits != 16 && params.num_splits != 32) {
            throw std::runtime_error("MSA128 splitkv currently only supports num_splits in {1,2,4,8,16,32}");
        }
        // Two waves own two KV heads. The pair of blocks covers all 64 Q heads.
        // With one split they store BF16 output directly, without a combine kernel.
        dimGrid.x *= 2;
        dimBlock.x = 128;
        dimGrid.y = params.num_splits;
        BOOL_SWITCH(params.mtp > 1, Is_MTP, [&] {
            BOOL_SWITCH(params.is_causal, Is_causal, [&] {
                BOOL_SWITCH(params.decode_use_c_load, DecodeCLoad, [&] {
                    if (params.seqlen_k < params.topk) {
                        flash::flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4_splitkv<
                            Kernel_traits, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, true, DecodeCLoad, Flash_fwd_mla_params_dsa>
                            <<<dimGrid, dimBlock, 16 * 1024, stream>>>(params);
                    } else {
                        flash::flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4_splitkv<
                            Kernel_traits, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, false, DecodeCLoad, Flash_fwd_mla_params_dsa>
                            <<<dimGrid, dimBlock, 16 * 1024, stream>>>(params);
                    }
                });
            });
        });
    } else {
        if (params.topk != 2048) {
            throw std::runtime_error("MSA128 prefill currently only supports topk == 2048");
        }
        const bool use_h4 = params.h_k == 4;
        BOOL_SWITCH(params.mtp > 1, Is_MTP, [&] {
            BOOL_SWITCH(params.is_causal, Is_causal, [&] {
                if (use_h4) {
                    // h4bt prefill uses kBlockN=128 (twice the KV tile) to halve softmax/rescale
                    // barriers and index prefetch cadence. Non-h4bt paths keep kBlockN=64.
                    constexpr int kBlockN_h4bt = 128;
                    using Kernel_traits_h4bt = Flash_fwd_kernel_traits<
                        Headdim, HeaddimV, kBlockM, kBlockN_h4bt, 32/*kBlockK*/, WARP_M, 64/*WARP_N*/, 2,
                        false, false, T, T>;
                    const int h_q_runtime = params.ngroups * params.h_k; /* 64x4 */
                    const int s_q_tokens = params.seqlen_q / h_q_runtime;
                    const int tokens_per_cta = kBlockM / params.ngroups;
                    if (tokens_per_cta <= 0 || kBlockM % params.ngroups != 0) {
                        throw std::runtime_error("MSA128 h4bt: kBlockM must be positive multiple of ngroups");
                    }
                    // Ceil so tail tokens get their own CTA; kernel clamps inactive warps' token
                    // to (s_q - 1) and gates output writes on warp_active.
                    dim3 dimGrid_bt;
                    dimGrid_bt.x = (s_q_tokens + tokens_per_cta - 1) / tokens_per_cta;
                    dimGrid_bt.y = params.h_k;
                    dimGrid_bt.z = params.b;

                    // NeedIndexGuard only sanitizes index >= seqlen_k when the window is
                    // shorter than topk. Stage2 -1 padding on a large cache is handled in
                    // the h4 QK/PV helpers (safe C load + score mask), not by this flag.
                    if (params.decode_use_c_load) {
                        flash::msa_prefill_nopage_64_h4bt_n32_ss<
                            Kernel_traits_h4bt, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, false, Flash_fwd_mla_params_dsa, true>
                            <<<dimGrid_bt, dimBlock, kMsaSmemBytes, stream>>>(params);
                    } else if (params.seqlen_k < params.topk) {
                        flash::msa_prefill_nopage_64_h4bt_n32_ss<
                            Kernel_traits_h4bt, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, true, Flash_fwd_mla_params_dsa>
                            <<<dimGrid_bt, dimBlock, kMsaSmemBytes, stream>>>(params);
                    } else {
                        flash::msa_prefill_nopage_64_h4bt_n32_ss<
                            Kernel_traits_h4bt, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, false, Flash_fwd_mla_params_dsa>
                            <<<dimGrid_bt, dimBlock, kMsaSmemBytes, stream>>>(params);
                    }
                } else {
                    flash::flash_fwd_mla_decode_kernel_gfx938_msa_prefill_topk2048_fast_nopage_64<
                        Kernel_traits, true, Is_dropout, false, Is_causal,
                        IsEvenMNConst, true, false, Is_MTP, 0, true, Flash_fwd_mla_params_dsa>
                        <<<dimGrid, dimBlock, kMsaSmemBytes, stream>>>(params);
                }
            });
        });
    }
}

// MSA128_FP8_PREFILL_KERNEL=v1|v2 (default v2). MSA128_FP8_PREFILL_SLOTS=2|3|4
// is the v2 per-warp ring depth (LDS per CTA = 8KB * slots).
static inline int msa128_fp8_prefill_kernel_version() {
    const char* env = std::getenv("MSA128_FP8_PREFILL_KERNEL");
    if (env == nullptr || env[0] == '\0') return 2;
    const std::string v(env);
    if (v == "v1" || v == "1") return 1;
    if (v == "v2" || v == "2") return 2;
    throw std::runtime_error("MSA128_FP8_PREFILL_KERNEL must be v1 or v2, got " + v);
}

static inline int msa128_fp8_prefill_v2_slots() {
    const char* env = std::getenv("MSA128_FP8_PREFILL_SLOTS");
    if (env == nullptr || env[0] == '\0') return 2;
    const int n = std::atoi(env);
    if (n != 2 && n != 3 && n != 4) {
        throw std::runtime_error("MSA128_FP8_PREFILL_SLOTS must be 2, 3 or 4");
    }
    return n;
}

template<typename T>
static inline void run_msa128_fp8_prefill_64x4_dispatch(Flash_fwd_mla_params_dsa& params, hipStream_t stream) {
    if (params.h_k != 4) {
        throw std::runtime_error("MSA128 FP8 prefill only supports 64:4 (h_k == 4)");
    }
    if (params.topk != 2048) {
        throw std::runtime_error("MSA128 FP8 prefill currently only supports topk == 2048");
    }
    constexpr int Headdim = 128;
    constexpr int HeaddimV = 128;
    constexpr int kBlockM = 64;
    constexpr int kBlockN_h4bt = 128;
    constexpr int WARP_M = 16;

    using Kernel_traits_h4bt = Flash_fwd_kernel_traits<
        Headdim, HeaddimV, kBlockM, kBlockN_h4bt, 32/*kBlockK*/, WARP_M, 64/*WARP_N*/, 2,
        false, false, T, T>;

    dim3 dimBlock;
    dimBlock.x = std::min((kBlockM / WARP_M) * 64, 1024);
    dimBlock.y = 1;
    dimBlock.z = 1;

    const int h_q_runtime = params.ngroups * params.h_k;
    const int s_q_tokens = params.seqlen_q / h_q_runtime;
    const int tokens_per_cta = kBlockM / params.ngroups;
    if (tokens_per_cta <= 0 || kBlockM % params.ngroups != 0) {
        throw std::runtime_error("MSA128 FP8 h4bt: kBlockM must be positive multiple of ngroups");
    }
    dim3 dimGrid_bt;
    dimGrid_bt.x = (s_q_tokens + tokens_per_cta - 1) / tokens_per_cta;
    dimGrid_bt.y = params.h_k;
    dimGrid_bt.z = params.b;

    if (msa128_fp8_prefill_kernel_version() == 2) {
        const int n_slots = msa128_fp8_prefill_v2_slots();
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            BOOL_SWITCH(params.seqlen_k < params.topk, NeedIndexGuard, [&] {
                auto launch = [&](auto slots_c) {
                    constexpr int N_SLOTS = decltype(slots_c)::value;
                    // Two 2 KiB slots per wave. Use four CTAs per CU on
                    // long contexts, three when a shorter window fits better.
                    if constexpr (4 * N_SLOTS * 2048 > 21 * 1024) {
                        throw std::runtime_error("MSA128_FP8_PREFILL_SLOTS must be 2 (ring must fit 21KB LDS)");
                    } else {
                        flash::msa_prefill_nopage_64_h4bt_n32_fp8_v2<
                            Kernel_traits_h4bt, Is_causal, NeedIndexGuard, N_SLOTS, Flash_fwd_mla_params_dsa>
                            <<<dimGrid_bt, dimBlock, (params.seqlen_k >= 65536 ? 16 : 21) * 1024, stream>>>(params);
                    }
                };
                if (n_slots == 2) {
                    launch(std::integral_constant<int, 2>{});
                } else if (n_slots == 3) {
                    launch(std::integral_constant<int, 3>{});
                } else {
                    launch(std::integral_constant<int, 4>{});
                }
            });
        });
        return;
    }

    constexpr bool Is_dropout = false;
    constexpr bool IsEvenMNConst = false;
    BOOL_SWITCH(params.mtp > 1, Is_MTP, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            if (params.seqlen_k < params.topk) {
                flash::msa_prefill_nopage_64_h4bt_n32_fp8<
                    Kernel_traits_h4bt, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, true, Flash_fwd_mla_params_dsa>
                    <<<dimGrid_bt, dimBlock, kMsaSmemBytes, stream>>>(params);
            } else {
                flash::msa_prefill_nopage_64_h4bt_n32_fp8<
                    Kernel_traits_h4bt, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, false, Flash_fwd_mla_params_dsa>
                    <<<dimGrid_bt, dimBlock, kMsaSmemBytes, stream>>>(params);
            }
        });
    });
}

template<typename T, typename Params>
static inline void run_msa128_fp8_decode_64x4_dispatch(Params& params, hipStream_t stream) {
    if (params.h_k != 4) {
        throw std::runtime_error("MSA128 FP8 decode only supports 64:4 (h_k == 4)");
    }
    if (params.topk != 2048) {
        throw std::runtime_error("MSA128 FP8 decode currently only supports topk == 2048");
    }
    if (params.num_splits != 1 && params.num_splits != 2
        && params.num_splits != 4 && params.num_splits != 8
        && params.num_splits != 16) {
        throw std::runtime_error("MSA128 FP8 decode only supports num_splits in {1,2,4,8,16}");
    }
    constexpr int Headdim = 128;
    constexpr int HeaddimV = 128;
    constexpr int kBlockM = 64;
    constexpr int kBlockN = 128;
    constexpr int WARP_M = 16;

    using Kernel_traits = Flash_fwd_kernel_traits<
        Headdim, HeaddimV, kBlockM, kBlockN, 32, WARP_M, 64, 2,
        false, false, T, T>;

    dim3 dimBlock;
    dimBlock.x = std::min((kBlockM / WARP_M) * 64, 1024);
    dimBlock.y = 1;
    dimBlock.z = 1;

    dim3 dimGrid;
    // splitkv: seqlen_q = s_q * h_q, kBlockM = h_q, so grid.x = s_q (one CTA per
    // token, warp == kv_head).
    dimGrid.x = (params.seqlen_q + kBlockM - 1) / kBlockM;
    dimGrid.y = params.num_splits;
    dimGrid.z = params.b;

    // FourTokenCta: the prefill CTA shape, one kv_head x tokens_per_cta query
    // tokens, one warp per token. Only taken when s_q divides evenly, because
    // at s_q == 1 it would be 4x the CTAs with 3 of 4 warps idle -- and that is
    // exactly the low-parallelism shape split-KV exists for. splitkv additionally
    // packs the split into grid.y, kv_head fast-varying.
    const int s_q_tokens = params.seqlen_q / (params.ngroups * params.h_k);
    const int tokens_per_cta = kBlockM / params.ngroups;
    if (tokens_per_cta <= 0 || kBlockM % params.ngroups != 0) {
        throw std::runtime_error("MSA128 FP8 decode: kBlockM must be a positive multiple of ngroups");
    }
    const bool four_token_cta = (s_q_tokens > 0) && (s_q_tokens % tokens_per_cta == 0);
    dim3 dimGrid_bt;
    dimGrid_bt.x = (s_q_tokens + tokens_per_cta - 1) / tokens_per_cta;
    dimGrid_bt.y = params.h_k;
    dimGrid_bt.z = params.b;

    dim3 dimGrid_split_bt = dimGrid_bt;
    dimGrid_split_bt.y = params.h_k * params.num_splits;

    constexpr bool Is_dropout = false;
    constexpr bool IsEvenMNConst = false;
    BOOL_SWITCH(params.mtp > 1, Is_MTP, [&] {
        BOOL_SWITCH(params.is_causal, Is_causal, [&] {
            BOOL_SWITCH(four_token_cta, FourTokenCta, [&] {
                if (params.num_splits == 1) {
                    // 16KB is exactly the kv_lds K/V staging region (2 stages
                    // x 4 warps x 2KB); index metadata is register-resident.
                    const dim3 grid = FourTokenCta ? dimGrid_bt : dimGrid;
                    if (!flash::msa128_page_input<Params> && params.seqlen_k < params.topk) {
                        flash::msa_decode_nopage_64_h4_fp8<
                            Kernel_traits, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, true, FourTokenCta, Params>
                            <<<grid, dimBlock, 16 * 1024, stream>>>(params);
                    } else {
                        flash::msa_decode_nopage_64_h4_fp8<
                            Kernel_traits, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, false, FourTokenCta, Params>
                            <<<grid, dimBlock, 16 * 1024, stream>>>(params);
                    }
                } else {
                    // Split a small grid across two blocks per query, retaining
                    // the original four-token mapping and larger batch grid.
                    if (!FourTokenCta && params.b * dimGrid.x <= 32) {
                        dimGrid.x *= 2;
                        dimBlock.x = 128;
                    }
                    const dim3 grid = FourTokenCta ? dimGrid_split_bt : dimGrid;
                    if (!flash::msa128_page_input<Params> && params.seqlen_k < params.topk) {
                        flash::msa_decode_nopage_64_h4_splitkv_fp8<
                            Kernel_traits, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, true, FourTokenCta, Params>
                            <<<grid, dimBlock, (dimBlock.x == 128 ? 12 : 16) * 1024, stream>>>(params);
                    } else {
                        flash::msa_decode_nopage_64_h4_splitkv_fp8<
                            Kernel_traits, true, Is_dropout, false, Is_causal,
                            IsEvenMNConst, true, false, Is_MTP, 0, false, FourTokenCta, Params>
                            <<<grid, dimBlock, (dimBlock.x == 128 ? 12 : 16) * 1024, stream>>>(params);
                    }
                }
            });
        });
    });
}

template<typename T>
static inline void run_msa128_pages(const Flash_fwd_mla_params_dsa& params,
                                    PageMap pages, hipStream_t stream) {
    using P = flash::Msa128PageParams;
    P p{params, pages};
    using Prefill = Flash_fwd_kernel_traits<128, 128, 64, 128, 32, 16, 64, 2, false, false, T, T>;
    if (p.num_splits == 0) {
        dim3 grid((p.max_seqlen + 3) / 4, 4);
        if (p.is_e4m3) {
            // The two-slot ring needs 16 KiB (four CTAs/CU). Padding to
            // 21 KiB limits residency to three. Use four for a single full
            // round, or when it leaves fewer idle slots on a saturated grid.
            const int cus = std::max(1, p.cu_count);
            const int blocks = (int64_t(grid.x) * grid.y + cus - 1) / cus;
            const bool large = p.seqlen_k >= 65536;
            const bool fill = blocks == 4 ||
                (!large && p.seqlen_k >= 2LL * p.topk * pages.batch &&
                 (blocks + 3) / 4 * 4 < (blocks + 2) / 3 * 3);
            // In a short causal prefill with little prefix, the last
            // round of the reversed grid has much less work to do.
            const int prefix = p.seqlen_k - p.max_seqlen;
            const bool short_pool = p.seqlen_k <= p.topk;
            const bool compact = short_pool && blocks > 4 && prefix >= 0 && prefix < 128;
            const int lds = (large || fill || compact) ? 16 * 1024 : kMsaSmemBytes;
            // Amortize a shared base over four 32-token loads. For short
            // pools this variant also visits the longest queries first.
            const bool share = blocks <= 3 || fill || compact || (short_pool && blocks >= 6) ||
                               (!large && blocks % 3 == 0) || p.seqlen_k >= 131072LL * pages.batch;
            BOOL_SWITCH(share, SharePageBase, [&] {
                flash::msa_prefill_nopage_64_h4bt_n32_fp8_v2<Prefill, false, false, 2, P, SharePageBase>
                    <<<grid, 256, lds, stream>>>(p);
            });
        } else {
            flash::msa_prefill_nopage_64_h4bt_n32_ss<
                Prefill, true, false, false, false, false, true, false, false, 0, false, P>
                <<<grid, 256, kMsaSmemBytes, stream>>>(p);
        }
    } else if (p.is_e4m3) {
        run_msa128_fp8_decode_64x4_dispatch<T>(p, stream);
    } else {
        using Decode = Flash_fwd_kernel_traits<128, 128, 64, 64, 32, 16, 64, 2, false, false, T, T>;
        dim3 grid(2 * p.max_seqlen, p.num_splits, p.b);
        flash::flash_fwd_mla_decode_kernel_gfx938_msa_decode_nopage_64_h4_splitkv<
            Decode, true, false, false, false, false, true, false, false, 0, false, false, P>
            <<<grid, 128, 16 * 1024, stream>>>(p);
    }
}

}  // namespace msa128::stage3
