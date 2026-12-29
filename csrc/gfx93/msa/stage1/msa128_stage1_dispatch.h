#pragma once

#include <cstdlib>
#include <string>

#include <hip/hip_runtime.h>
#include <torch/extension.h>

#include "msa128_stage1_common.cuh"
#include "msa128_stage1_launch.h"

// MSA Stage1 kernel routing. The host entry (msa128_stage1_page_max.cu) asks
// select_stage1() for a kernel given (arch, dtype, phase) and launches it through
// dispatch_msa128_stage1(); it never names a kernel itself.
//
// One kernel file per (phase, dtype, platform), same-class kernels share a file:
//
//   phase    dtype  platform  file                                    kernels (default first)
//   prefill  bf16   gfx938    msa128_stage1_prefill_bf16_gfx938.cu    v10, v6, v6_64, v6_pair
//   decode   bf16   gfx938    msa128_stage1_decode_bf16_gfx938.cu     v8, v7, v9   (is_decode and is_verify)
//   prefill  fp8    gfx938    msa128_stage1_prefill_fp8_gfx938.cu     v8, v10, v9, v7, v6, v4, v1, v2
//   decode   fp8    gfx938    msa128_stage1_decode_fp8_gfx938.cu      v1   (is_decode and is_verify)
//   *        *      gfx946    (reserved: bf16 / fp8 / fp4 land here)
//
// Adding a platform / dtype: add the kernel file, declare its launcher in
// msa128_stage1_launch.h, add a Stage1Kernel value and one row in select_stage1() and
// dispatch_msa128_stage1().
//
// Overrides for A/B and debugging (ignored when the arch cannot run the choice):
//   MSA_STAGE1_KERNEL             v10|v6|v6_64|v6_pair (bf16 prefill), v7|v8|v9 (bf16 decode)
//   MSA_STAGE1_FP8_KERNEL  v1|v2|v4|v6|v7|v8|v9|v10 (fp8 prefill); v7prof / v8prof / v9prof / v10prof = + cycle timeline
//   MSA_STAGE1_FP8_PAGES   4|8|16|32 pages per CTA (fp8 v8 only; default: chosen per launch)
//   MSA_STAGE1_DECODE_FP8_KERNEL  v1 (fp8 decode)

// kDecode: q = 1 per request. kVerify: dspark enabled, q = 1 * dspark_token = 8 per request.
// Both run the decode kernels.
enum class Stage1Phase { kPrefill, kDecode, kVerify };
enum class Stage1Dtype { kBf16, kFp8 };
enum class Stage1Arch { kUnknown, kGfx936, kGfx938, kGfx946 };

enum class Stage1Kernel {
    kPrefillBf16V10,  // default: v5 tile, lean hot loop + in-place MLS pipeline
    kPrefillBf16V6,
    kPrefillBf16V6BM64,
    kPrefillBf16V6Pair,
    kDecodeBf16V1,  // MSA_STAGE1_KERNEL=v7
    kDecodeBf16V2,  // MSA_STAGE1_KERNEL=v8
    kDecodeBf16V3,  // MSA_STAGE1_KERNEL=v9
    kPrefillFp8V1,
    kPrefillFp8V2,
    kPrefillFp8V4,  // v1 + warp-uniform masks, v_max3, overlapped DS_READ
    kPrefillFp8V6,  // v4 without hot-loop branches
    kPrefillFp8V7,  // default: v6 + batched DS_READ + ds_swizzle reductions
    kPrefillFp8V7Prof,  // debug: v7 with a cycle timeline, read via msa128_stage1_fp8_profile()
    kPrefillFp8V8,      // default: v7 + batched fold, page-id prefetch, page skip, pages/CTA rule
    kPrefillFp8V8Prof,  // debug: v8 with a cycle timeline
    kPrefillFp8V9,      // experimental: v8 + short prologue (early Q MLS, DPP bounds), paired folds
    kPrefillFp8V9Prof,  // debug: v9 with a cycle timeline
    kPrefillFp8V10,     // experimental: v8 loop with a two-stage (ping-pong) K buffer, 16 KB LDS
    kPrefillFp8V10Prof, // debug: v10 with a cycle timeline
    kDecodeFp8V1,
};

// What the host needs to tile the work and prepare metadata for a kernel.
struct Stage1Selection {
    Stage1Kernel kernel;
    int block_m;          // rows (tokens x heads/kv head) per CTA
    int pages_per_group;  // pages walked per CTA
    bool is_v6_bm64;      // v6_64 / v6_pair: BlockM 64 for Hq=4, Hkv=1
    bool is_v6_pair;
    bool auto_pages;      // the host picks pages_per_group from the launch shape
};

inline Stage1Arch stage1_arch_from_name(const std::string& name) {
    if (name.rfind("gfx938", 0) == 0) return Stage1Arch::kGfx938;
    if (name.rfind("gfx936", 0) == 0) return Stage1Arch::kGfx936;
    if (name.rfind("gfx946", 0) == 0) return Stage1Arch::kGfx946;
    return Stage1Arch::kUnknown;
}

// The framework passes the phase as three bools; exactly one must be set.
inline Stage1Phase stage1_phase_from_flags(bool is_prefill, bool is_decode, bool is_verify) {
    TORCH_CHECK(int(is_prefill) + int(is_decode) + int(is_verify) == 1,
                "exactly one of is_prefill / is_decode / is_verify must be true, got is_prefill=",
                is_prefill, " is_decode=", is_decode, " is_verify=", is_verify);
    return is_prefill ? Stage1Phase::kPrefill : is_decode ? Stage1Phase::kDecode
                                                          : Stage1Phase::kVerify;
}

namespace stage1_detail {

inline const char* env(const char* name) {
    const char* e = std::getenv(name);
    return (e == nullptr || e[0] == '\0') ? nullptr : e;
}

inline Stage1Selection make(Stage1Kernel k, int block_m, int pages, bool auto_pages = false) {
    return Stage1Selection{k, block_m, pages, false, false, auto_pages};
}

// gfx938 bf16 prefill: v10 default (+4.5-19% over the removed v5, 2026-11-04).
inline Stage1Selection prefill_bf16_gfx938(int Hq, int Hkv) {
    const char* e = env("MSA_STAGE1_KERNEL");
    const std::string s = e != nullptr ? e : "";
    if (s == "v6") return make(Stage1Kernel::kPrefillBf16V6, kPrefillBlockM, kPrefillPages);
    if (s == "v6_64" || s == "v6_pair") {
        // BlockM 64 only exists for Hq=4 / Hkv=1; other shapes fall back to the 256 tile.
        Stage1Selection sel = make(Stage1Kernel::kPrefillBf16V6, kPrefillBlockM, kPrefillPages);
        if (Hq == 4 && Hkv == 1) {
            sel.kernel = s == "v6_64" ? Stage1Kernel::kPrefillBf16V6BM64
                                      : Stage1Kernel::kPrefillBf16V6Pair;
            sel.block_m = 64;
            sel.is_v6_bm64 = true;
            sel.is_v6_pair = s == "v6_pair";
        }
        return sel;
    }
    return make(Stage1Kernel::kPrefillBf16V10, kPrefillBlockM, kPrefillPages, true);
}

// gfx938 bf16 decode: v8 default.
inline Stage1Selection decode_bf16_gfx938() {
    const char* e = env("MSA_STAGE1_KERNEL");
    const std::string s = e != nullptr ? e : "";
    if (s == "v7") return make(Stage1Kernel::kDecodeBf16V1, kDecodeBlockM, kPrefillPages);
    if (s == "v9") return make(Stage1Kernel::kDecodeBf16V3, kDecodeBlockM, kDecodeV3Pages);
    return make(Stage1Kernel::kDecodeBf16V2, kDecodeV2BlockM, kDecodeV2Pages, true);
}

// gfx938 fp8 prefill: v8 default (+5..15% over v7, 2026-11-05; v7 = v6 speed with leaner ISA,
// v6 is +3-7% over v4 on long-kv / paged).
inline Stage1Selection prefill_fp8_gfx938() {
    const char* e = env("MSA_STAGE1_FP8_KERNEL");
    const std::string s = e != nullptr ? e : "v8";
    if (s == "v1") return make(Stage1Kernel::kPrefillFp8V1, kPrefillBlockM, kPrefillPages);
    if (s == "v2") return make(Stage1Kernel::kPrefillFp8V2, kPrefillBlockM, kPrefillPages);
    if (s == "v4") return make(Stage1Kernel::kPrefillFp8V4, kPrefillBlockM, kPrefillPages);
    if (s == "v6") return make(Stage1Kernel::kPrefillFp8V6, kPrefillBlockM, kPrefillPages);
    if (s == "v7") return make(Stage1Kernel::kPrefillFp8V7, kPrefillBlockM, kPrefillPages);
    if (s == "v7prof") return make(Stage1Kernel::kPrefillFp8V7Prof, kPrefillBlockM, kPrefillPages);
    if (s == "v8" || s == "v8prof" || s == "v9" || s == "v9prof" || s == "v10" || s == "v10prof") {
        // Pages per CTA: Q load + metadata are paid once per CTA, so more pages amortize them.
        // MSA_STAGE1_FP8_PAGES pins the page count; otherwise the host picks it per launch
        // (stage1_choose_pages below).
        const char* pe = env("MSA_STAGE1_FP8_PAGES");
        const int pages = pe != nullptr ? std::atoi(pe) : kPrefillPages;
        TORCH_CHECK(pages == 4 || pages == 8 || pages == 16 || pages == 32,
                    "MSA_STAGE1_FP8_PAGES must be 4, 8, 16 or 32, got ", pages);
        Stage1Selection sel = make(s == "v8"   ? Stage1Kernel::kPrefillFp8V8
                                   : s == "v8prof" ? Stage1Kernel::kPrefillFp8V8Prof
                                   : s == "v9"   ? Stage1Kernel::kPrefillFp8V9
                                   : s == "v9prof" ? Stage1Kernel::kPrefillFp8V9Prof
                                   : s == "v10"  ? Stage1Kernel::kPrefillFp8V10
                                                 : Stage1Kernel::kPrefillFp8V10Prof,
                                   kPrefillBlockM, pages);
        sel.auto_pages = pe == nullptr;
        return sel;
    }
    TORCH_CHECK(false, "MSA_STAGE1_FP8_KERNEL must be v1, v2, v4, v6, v7, v7prof, v8, v8prof, v9, v9prof, v10 or v10prof, got ", s);
    return make(Stage1Kernel::kPrefillFp8V7, kPrefillBlockM, kPrefillPages);
}

// gfx938 fp8 decode: v1 default.
inline Stage1Selection decode_fp8_gfx938() {
    const char* e = env("MSA_STAGE1_DECODE_FP8_KERNEL");
    const std::string s = e != nullptr ? e : "v1";
    if (s == "v1") return make(Stage1Kernel::kDecodeFp8V1, kFp8DecodeBlockM, kFp8DecodePages, true);
    TORCH_CHECK(false, "MSA_STAGE1_DECODE_FP8_KERNEL must be v1, got ", s);
    return make(Stage1Kernel::kDecodeFp8V1, kFp8DecodeBlockM, kFp8DecodePages, true);
}

}  // namespace stage1_detail

// ctas_at(p) counts the grid before causal masking. FP8 decode assigns one
// page per wave, so a four-page group is enough to use a whole CTA. For
// larger grids keep the original grouping to amortize the Q load.
template <class CtasAt>
inline int stage1_choose_pages(const Stage1Selection& sel, int num_cus, CtasAt ctas_at) {
    if (num_cus <= 0) return sel.pages_per_group;
    const int64_t cus = num_cus;
    if (sel.kernel == Stage1Kernel::kDecodeBf16V2) {
        // One wave owns a BF16 CTA. Keep one page for latency-limited
        // grids and for long streams. Mid-sized grids reuse Q over three
        // pages to avoid a lightly populated final round of waves.
        const int64_t work = ctas_at(1);
        return work > 8 * cus && work <= 32 * cus ? 3 : sel.pages_per_group;
    }
    if (sel.kernel == Stage1Kernel::kDecodeFp8V1)
        return ctas_at(kWarps) <= 4 * cus ? kWarps : sel.pages_per_group;

    // Prefill shares each page across four waves. Split small grids more
    // finely, then grow the group once there are enough CTAs to hide MLS.
    const int64_t work = ctas_at(1);
    if (work <= 2 * cus) return 1;
    // One page still fits in three rounds. Right above two rounds,
    // keep the short final group to amortize the Q loads.
    if (work > 9 * cus / 4 && work <= 3 * cus) return 1;
    if (work <= 8 * cus) return 2;
    // Avoid lightly occupied last rounds with four pages per CTA.
    // The three- and five-page groups cap the longest stream at 15
    // and 30 pages. Include per-request rounding in the CTA count.
    if (sel.kernel == Stage1Kernel::kPrefillFp8V8) {
        if (work > 13 * cus && work <= 15 * cus && ctas_at(3) <= 5 * cus) return 3;
        if (work > 28 * cus && work < 30 * cus && ctas_at(5) < 6 * cus) return 5;
    }
    // Use 16 or 32 pages if at least 2.5 rounds of six CTAs/CU remain.
    if (ctas_at(32) >= 15 * cus) return 32;
    if (ctas_at(16) >= 15 * cus) return 16;
    // Reuse Q over twelve BF16 pages while retaining 18-20 CTAs/CU.
    if (sel.kernel == Stage1Kernel::kPrefillBf16V10 &&
        work > 216 * cus && ctas_at(12) <= 20 * cus) return 12;
    const int rounds = sel.kernel == Stage1Kernel::kPrefillBf16V10 ? 4 : 6;
    return ctas_at(kPrefillPages) < rounds * cus ? 4 : kPrefillPages;
}

// (arch, dtype, phase) -> kernel + tile. Unsupported combinations raise.
inline Stage1Selection select_stage1(Stage1Arch arch, Stage1Dtype dtype, Stage1Phase phase,
                                     int Hq, int Hkv) {
    switch (arch) {
        case Stage1Arch::kGfx938:
            if (dtype == Stage1Dtype::kBf16) {
                return phase == Stage1Phase::kPrefill ? stage1_detail::prefill_bf16_gfx938(Hq, Hkv)
                                                      : stage1_detail::decode_bf16_gfx938();  // decode and verify
            }
            return phase == Stage1Phase::kPrefill ? stage1_detail::prefill_fp8_gfx938()
                                                  : stage1_detail::decode_fp8_gfx938();
        case Stage1Arch::kGfx946:  // reserved: bf16 / fp8 / fp4 kernels are added here
            TORCH_CHECK(false, "Stage1 has no gfx946 kernel yet");
            break;
        default:
            break;
    }
    TORCH_CHECK(false, "Stage1 requires gfx938, got an unsupported GPU architecture");
    return Stage1Selection{};
}

inline bool stage1_is_fp8(Stage1Kernel k) {
    return k == Stage1Kernel::kPrefillFp8V1 || k == Stage1Kernel::kPrefillFp8V2 ||
           k == Stage1Kernel::kPrefillFp8V4 || k == Stage1Kernel::kPrefillFp8V6 ||
           k == Stage1Kernel::kDecodeFp8V1  || k == Stage1Kernel::kPrefillFp8V7 ||
           k == Stage1Kernel::kPrefillFp8V7Prof || k == Stage1Kernel::kPrefillFp8V8 ||
           k == Stage1Kernel::kPrefillFp8V8Prof || k == Stage1Kernel::kPrefillFp8V9 ||
           k == Stage1Kernel::kPrefillFp8V9Prof || k == Stage1Kernel::kPrefillFp8V10 ||
           k == Stage1Kernel::kPrefillFp8V10Prof;
}
inline bool stage1_is_decode(Stage1Kernel k) {
    return k == Stage1Kernel::kDecodeBf16V1 || k == Stage1Kernel::kDecodeBf16V2 ||
           k == Stage1Kernel::kDecodeBf16V3 || k == Stage1Kernel::kDecodeFp8V1;
}

// Launches the selected kernel. q/k/d are raw device pointers; q_scale/k_scale are fp8 only.
inline void dispatch_msa128_stage1(
    const Stage1Selection& sel, const void* q, const void* k, float* d, const uint32_t* key_end,
    const int* page_ids, const int* meta, const int* work_prefix, int B, int total_work, int Hq,
    int Hkv, int total_q, int max_k_tiles, bool batch_pair, hipStream_t stream,
    const float* q_scale, const float* k_scale) {
    const int key_stride = Hkv * kHeadDim;
    switch (sel.kernel) {
        case Stage1Kernel::kPrefillBf16V10:
        case Stage1Kernel::kPrefillBf16V6:
        case Stage1Kernel::kPrefillBf16V6BM64:
        case Stage1Kernel::kPrefillBf16V6Pair:
            launch_msa128_stage1_prefill_bf16_gfx938(
                sel.kernel == Stage1Kernel::kPrefillBf16V10 ? 10 : 6,
                static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k), d, key_end,
                page_ids, meta, work_prefix, B, total_work, Hq, Hkv, key_stride, total_q,
                max_k_tiles, sel.block_m, batch_pair, stream);
            break;
        case Stage1Kernel::kDecodeBf16V1:
        case Stage1Kernel::kDecodeBf16V2:
        case Stage1Kernel::kDecodeBf16V3:
            launch_msa128_stage1_decode_bf16_gfx938(
                sel.kernel == Stage1Kernel::kDecodeBf16V1 ? 7
                : sel.kernel == Stage1Kernel::kDecodeBf16V3 ? 9 : 8,
                static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k), d, key_end,
                page_ids, meta, work_prefix, B, total_work, Hq, Hkv, key_stride, total_q,
                max_k_tiles, stream);
            break;
        case Stage1Kernel::kPrefillFp8V1:
        case Stage1Kernel::kPrefillFp8V2:
        case Stage1Kernel::kPrefillFp8V4:
        case Stage1Kernel::kPrefillFp8V6:
        case Stage1Kernel::kPrefillFp8V7:
        case Stage1Kernel::kPrefillFp8V7Prof:
        case Stage1Kernel::kPrefillFp8V8:
        case Stage1Kernel::kPrefillFp8V8Prof:
        case Stage1Kernel::kPrefillFp8V9:
        case Stage1Kernel::kPrefillFp8V9Prof:
        case Stage1Kernel::kPrefillFp8V10:
        case Stage1Kernel::kPrefillFp8V10Prof:
            launch_msa128_stage1_prefill_fp8_gfx938(
                sel.kernel == Stage1Kernel::kPrefillFp8V1 ? kStage1Fp8V1
                : sel.kernel == Stage1Kernel::kPrefillFp8V2 ? kStage1Fp8V2
                : sel.kernel == Stage1Kernel::kPrefillFp8V4 ? kStage1Fp8V4
                : sel.kernel == Stage1Kernel::kPrefillFp8V6 ? kStage1Fp8V6
                : sel.kernel == Stage1Kernel::kPrefillFp8V7 ? kStage1Fp8V7
                : sel.kernel == Stage1Kernel::kPrefillFp8V7Prof ? kStage1Fp8V7Prof
                : sel.kernel == Stage1Kernel::kPrefillFp8V8 ? kStage1Fp8V8
                : sel.kernel == Stage1Kernel::kPrefillFp8V8Prof ? kStage1Fp8V8Prof
                : sel.kernel == Stage1Kernel::kPrefillFp8V9 ? kStage1Fp8V9
                : sel.kernel == Stage1Kernel::kPrefillFp8V9Prof ? kStage1Fp8V9Prof
                : sel.kernel == Stage1Kernel::kPrefillFp8V10 ? kStage1Fp8V10 : kStage1Fp8V10Prof,
                static_cast<const uint8_t*>(q), static_cast<const uint8_t*>(k), d, key_end,
                page_ids, meta, work_prefix, q_scale, k_scale, B, total_work, Hq, Hkv, key_stride,
                total_q, max_k_tiles, stream);
            break;
        case Stage1Kernel::kDecodeFp8V1:
            launch_msa128_stage1_decode_fp8_gfx938(
                static_cast<const uint8_t*>(q), static_cast<const uint8_t*>(k), d, key_end,
                page_ids, meta, work_prefix, q_scale, k_scale, B, total_work, Hq, Hkv, key_stride,
                total_q, max_k_tiles, stream);
            break;
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "msa128_stage1_page_max launch failed: ",
                hipGetErrorString(error));
}
