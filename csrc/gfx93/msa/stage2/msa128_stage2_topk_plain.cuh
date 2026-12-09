// SPDX-License-Identifier: MIT
// Copied from aiter/csrc/kernels/topk_plain_kernels.cu (AdaptiveTopK /
// BlockTopkSort / WaveTopkSort / DPP bitonic). Specialized for MSA Stage2:
// fp32, k=16, warp=64, 1 block/row, 256 threads. ck_tile / warp_sort.h /
// topk_per_row radix path stripped (k=16 never used that dispatch).

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <hip/hip_runtime.h>

namespace msa128_stage2 {
namespace topk {

constexpr int kWarpSize = 64;
constexpr int kTopK = 16;
constexpr int kCapacity = 64;  // calc_capacity(16) = max(16, warp)
constexpr int kNumThreads = 256;
constexpr int kNumWaves = kNumThreads / kWarpSize;

#define MSA128_HIP_CHECK(val)                                                  \
    {                                                                          \
        utils::hip_check_((val), __FILE__, __LINE__);                          \
    }

namespace utils {

class HipException : public std::runtime_error {
public:
    explicit HipException(const std::string& what) : runtime_error(what) {}
};

inline void hip_check_(hipError_t val, const char* file, int line) {
    if (val != hipSuccess) {
        throw HipException(std::string(file) + ":" + std::to_string(line) + ": HIP error " +
                           std::to_string(val) + ": " + hipGetErrorString(val));
    }
}

template <size_t Multiple, typename T>
__inline__ __host__ __device__ constexpr T round_up_to_multiple_of(T value) {
    if (value == 0) {
        return 0;
    }
    static_assert(Multiple > 0, "Multiple must be positive.");
    return ((value - 1) / Multiple + 1) * Multiple;
}

template <typename T>
__inline__ __host__ __device__ constexpr T round_up_to_multiple_of(T value, size_t multiple) {
    return value > 0 ? ((value - 1) / multiple + 1) * multiple : 0;
}

template <typename T>
__inline__ __host__ __device__ constexpr bool is_power_of_2(T value) {
    return (value && !(value & (value - 1)));
}

}  // namespace utils

namespace numeric {

template <typename ComputeT>
__inline__ __device__ __host__ constexpr ComputeT get_lower_bound() {
    if constexpr (std::is_same_v<ComputeT, float>) {
        return -std::numeric_limits<float>::infinity();
    } else {
        static_assert(sizeof(ComputeT) == 0, "Unsupported compute type");
        __builtin_unreachable();
    }
}

template <bool FindLargest, typename ComputeT>
__inline__ __device__ __host__ constexpr ComputeT get_sentinel_value() {
    static_assert(FindLargest, "MSA Stage2 only selects largest");
    return get_lower_bound<ComputeT>();
}

template <bool FindLargest, typename ComputeT>
__device__ __host__ __forceinline__ constexpr bool is_preferred(ComputeT val, ComputeT baseline) {
    if constexpr (FindLargest) {
        return val > baseline;
    } else {
        return val < baseline;
    }
}

}  // namespace numeric

namespace dpp {

template <typename T, int dpp_i>
__device__ __forceinline__ T mov_dpp_i(T x) {
    static_assert(sizeof(T) == 4);
    return __builtin_bit_cast(
        T, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), dpp_i, 0xf, 0xf, true));
}

template <typename T, int dpp_i, int bank_mask>
__device__ __forceinline__ T upd_dpp_i(const T& old, T x) {
    static_assert(sizeof(T) == 4);
    return __builtin_bit_cast(
        T,
        __builtin_amdgcn_update_dpp(
            __builtin_bit_cast(int, old), __builtin_bit_cast(int, x), dpp_i, 0xf, bank_mask, true));
}

template <typename T>
__device__ __forceinline__ T dev_med3_(const T& a, const T& b, const T& c) {
    if constexpr (std::is_same_v<T, float>) {
        return __builtin_amdgcn_fmed3f(a, b, c);
    } else {
        auto max_0 = a > b ? a : b;
        auto min_0 = a > b ? b : a;
        auto max_1 = min_0 > c ? min_0 : c;
        return max_0 < max_1 ? max_0 : max_1;
    }
}

}  // namespace dpp

namespace sorting {

template <int stride>
struct StrideToDPP {
    static_assert(stride == 1 || stride == 2 || stride == 4 || stride == 8,
                  "DPP only supports stride 1, 2, 4, 8");
};

template <>
struct StrideToDPP<1> {
    static constexpr int dpp_i = 0xb1;
};
template <>
struct StrideToDPP<2> {
    static constexpr int dpp_i = 0x4e;
};
template <>
struct StrideToDPP<4> {
    static constexpr int dpp_i_shl = 260;
    static constexpr int bank_mask_shl = 0b0101;
    static constexpr int dpp_i_shr = 276;
    static constexpr int bank_mask_shr = 0b1010;
};
template <>
struct StrideToDPP<8> {
    static constexpr int dpp_i_shl = 264;
    static constexpr int bank_mask_shl = 0b0011;
    static constexpr int dpp_i_shr = 280;
    static constexpr int bank_mask_shr = 0b1100;
};

template <typename T, int stride>
__forceinline__ __device__ T mov_dpp(T x) {
    constexpr int dpp_i = StrideToDPP<stride>::dpp_i;
    return dpp::mov_dpp_i<T, dpp_i>(x);
}

template <typename T, int stride, bool shl>
__forceinline__ __device__ T upd_dpp(const T& old, T x) {
    constexpr int dpp_i = shl ? StrideToDPP<stride>::dpp_i_shl : StrideToDPP<stride>::dpp_i_shr;
    constexpr int bank_mask =
        shl ? StrideToDPP<stride>::bank_mask_shl : StrideToDPP<stride>::bank_mask_shr;
    return dpp::upd_dpp_i<T, dpp_i, bank_mask>(old, x);
}

template <typename T>
__forceinline__ __device__ T shfl_xor(T val, int stride) {
    return __builtin_bit_cast(T, __shfl_xor(__builtin_bit_cast(int, val), stride));
}

template <typename idxT, typename T>
__device__ __forceinline__ idxT select_idx(
    const idxT& idx_a, const idxT& idx_b, const T& val_a, const T& val_b, const T& selected_val) {
    return (selected_val == val_a) ? idx_a : idx_b;
}

template <typename ComputeT>
__forceinline__ __device__ constexpr ComputeT get_guard(const bool x) {
    if constexpr (std::is_same_v<ComputeT, float>) {
        return x ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    } else {
        return x ? std::numeric_limits<int>::lowest() : std::numeric_limits<int>::max();
    }
}

template <typename T, typename idxT, int stage, int stride>
__forceinline__ __device__ typename std::enable_if<(stride <= 2), void>::type
sort_step(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    bool reverse = (lane >> stage) & 2;
    bool is_second = lane & stride;

    const auto val = *val_arr;
    const auto idx = *idx_arr;
    T other = mov_dpp<T, stride>(val);
    idxT other_idx = mov_dpp<idxT, stride>(idx);

    T selected_val = dpp::dev_med3_(val, other, get_guard<T>(reverse != is_second));
    idxT selected_idx = select_idx(idx, other_idx, val, other, selected_val);

    *val_arr = selected_val;
    *idx_arr = selected_idx;
}

template <typename T, typename idxT, int stage, int stride>
__forceinline__ __device__ typename std::enable_if<(stride > 2 && stride <= 8), void>::type
sort_step(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    bool reverse = (lane >> stage) & 2;
    bool is_second = lane & stride;

    const auto val = *val_arr;
    const auto idx = *idx_arr;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    T other;
    other = upd_dpp<T, stride, true>(other, val);
    other = upd_dpp<T, stride, false>(other, val);
    idxT other_idx;
    other_idx = upd_dpp<idxT, stride, true>(other_idx, idx);
    other_idx = upd_dpp<idxT, stride, false>(other_idx, idx);
#pragma clang diagnostic pop

    T selected_val = dpp::dev_med3_(val, other, get_guard<T>(reverse != is_second));
    idxT selected_idx = select_idx(idx, other_idx, val, other, selected_val);

    *val_arr = selected_val;
    *idx_arr = selected_idx;
}

template <typename T, typename idxT, int stage, int stride>
__forceinline__ __device__ typename std::enable_if<(stride > 8), void>::type
sort_step(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    bool reverse = (lane >> stage) & 2;
    bool is_second = lane & stride;

    const auto val = *val_arr;
    const auto idx = *idx_arr;
    T other = shfl_xor(val, stride);
    idxT other_idx = shfl_xor(idx, stride);

    T selected_val = dpp::dev_med3_(val, other, get_guard<T>(reverse != is_second));
    idxT selected_idx = select_idx(idx, other_idx, val, other, selected_val);

    *val_arr = selected_val;
    *idx_arr = selected_idx;
}

template <bool ascending, typename T, typename idxT, int stride>
__forceinline__ __device__ typename std::enable_if<(stride <= 2), void>::type
merge_step(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    bool is_second = lane & stride;
    T& val = *val_arr;
    idxT& idx = *idx_arr;

    T other = mov_dpp<T, stride>(val);
    idxT other_idx = mov_dpp<idxT, stride>(idx);

    T selected_val = dpp::dev_med3_(val, other, get_guard<T>(ascending != is_second));
    idxT selected_idx = select_idx(idx, other_idx, val, other, selected_val);

    val = selected_val;
    idx = selected_idx;
}

template <bool ascending, typename T, typename idxT, int stride>
__forceinline__ __device__ typename std::enable_if<(stride > 2 && stride <= 8), void>::type
merge_step(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    bool is_second = lane & stride;
    T& val = *val_arr;
    idxT& idx = *idx_arr;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    T other;
    other = upd_dpp<T, stride, true>(other, val);
    other = upd_dpp<T, stride, false>(other, val);
    idxT other_idx;
    other_idx = upd_dpp<idxT, stride, true>(other_idx, idx);
    other_idx = upd_dpp<idxT, stride, false>(other_idx, idx);
#pragma clang diagnostic pop

    T selected_val = dpp::dev_med3_(val, other, get_guard<T>(ascending != is_second));
    idxT selected_idx = select_idx(idx, other_idx, val, other, selected_val);

    val = selected_val;
    idx = selected_idx;
}

template <bool ascending, typename T, typename idxT, int stride>
__forceinline__ __device__ typename std::enable_if<(stride > 8), void>::type
merge_step(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    bool is_second = lane & stride;
    T& val = *val_arr;
    idxT& idx = *idx_arr;

    T other = shfl_xor(val, stride);
    idxT other_idx = shfl_xor(idx, stride);

    T selected_val = dpp::dev_med3_(val, other, get_guard<T>(ascending != is_second));
    idxT selected_idx = select_idx(idx, other_idx, val, other, selected_val);

    val = selected_val;
    idx = selected_idx;
}

template <int size, bool ascending, typename T, typename idxT>
struct BitonicMerge;

template <int size, bool ascending, typename T, typename idxT>
struct BitonicSort;

template <bool ascending, typename T, typename idxT>
struct BitonicMerge<64, ascending, T, idxT> {
    __device__ static void merge(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
        merge_step<ascending, T, idxT, 32>(val_arr, idx_arr);
        merge_step<ascending, T, idxT, 16>(val_arr, idx_arr);
        merge_step<ascending, T, idxT, 8>(val_arr, idx_arr);
        merge_step<ascending, T, idxT, 4>(val_arr, idx_arr);
        merge_step<ascending, T, idxT, 2>(val_arr, idx_arr);
        merge_step<ascending, T, idxT, 1>(val_arr, idx_arr);
    }
};

template <bool ascending, typename T, typename idxT>
struct BitonicSort<64, ascending, T, idxT> {
    __device__ static void sort(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
        sort_step<T, idxT, 0, 1>(val_arr, idx_arr);

        sort_step<T, idxT, 1, 2>(val_arr, idx_arr);
        sort_step<T, idxT, 1, 1>(val_arr, idx_arr);

        sort_step<T, idxT, 2, 4>(val_arr, idx_arr);
        sort_step<T, idxT, 2, 2>(val_arr, idx_arr);
        sort_step<T, idxT, 2, 1>(val_arr, idx_arr);

        sort_step<T, idxT, 3, 8>(val_arr, idx_arr);
        sort_step<T, idxT, 3, 4>(val_arr, idx_arr);
        sort_step<T, idxT, 3, 2>(val_arr, idx_arr);
        sort_step<T, idxT, 3, 1>(val_arr, idx_arr);

        sort_step<T, idxT, 4, 16>(val_arr, idx_arr);
        sort_step<T, idxT, 4, 8>(val_arr, idx_arr);
        sort_step<T, idxT, 4, 4>(val_arr, idx_arr);
        sort_step<T, idxT, 4, 2>(val_arr, idx_arr);
        sort_step<T, idxT, 4, 1>(val_arr, idx_arr);

        BitonicMerge<64, ascending, T, idxT>::merge(val_arr, idx_arr);
    }
};

}  // namespace sorting

template <int capacity, typename DataT, typename IdxT>
struct WaveBuffer {
    using ComputeT = DataT;
    static constexpr int slots_per_lane = capacity / kWarpSize;
    static_assert(capacity >= kWarpSize && utils::is_power_of_2(capacity),
                  "Capacity must be power-of-2 and >= wave size");

    ComputeT priorities[slots_per_lane];
    IdxT positions[slots_per_lane];
    int lane_id;
    IdxT target_count;
    ComputeT sentinel;

    __device__ WaveBuffer(IdxT k, ComputeT sentinel_value)
        : lane_id(threadIdx.x & (kWarpSize - 1)), target_count(k), sentinel(sentinel_value) {
#pragma unroll
        for (int i = 0; i < slots_per_lane; ++i) {
            priorities[i] = sentinel;
        }
    }

    template <typename OutT>
    __device__ inline void flush_results(OutT* __restrict__ out_vals,
                                         IdxT* __restrict__ out_indices) const {
#pragma unroll
        for (int i = 0; i < slots_per_lane; ++i) {
            const IdxT global_slot = i * kWarpSize + lane_id;
            if (global_slot < target_count) {
                out_vals[global_slot] = priorities[i];
                out_indices[global_slot] = positions[i];
            }
        }
    }
};

template <int capacity, bool greater, typename DataT, typename IdxT>
struct WaveMergeHelper {
    using ComputeT = DataT;

    __device__ static void merge_sorted_range(WaveBuffer<capacity, DataT, IdxT>& buffer,
                                              const ComputeT* __restrict__ in,
                                              const IdxT* __restrict__ in_idx,
                                              IdxT start) {
        IdxT idx = start + kWarpSize - 1 - buffer.lane_id;
#pragma unroll
        for (int i = buffer.slots_per_lane - 1; i >= 0; --i, idx += kWarpSize) {
            if (idx < start + buffer.target_count) {
                ComputeT candidate = in[idx];
                if (numeric::is_preferred<greater, ComputeT>(candidate, buffer.priorities[i])) {
                    buffer.priorities[i] = candidate;
                    buffer.positions[i] = in_idx[idx];
                }
            }
        }
        sorting::BitonicMerge<capacity, !greater, ComputeT, IdxT>::merge(buffer.priorities,
                                                                         buffer.positions);
    }
};

template <int capacity, bool descending, typename DataT, typename IdxT>
struct WaveTopkSort {
    using ComputeT = DataT;

    __device__ WaveTopkSort(IdxT k, ComputeT sentinel) : buffer_(k, sentinel) {}

    template <class Input>
    __device__ void sort(Input in, IdxT start, IdxT end) {
        process_first_chunk(in, start, end);
        start += capacity;
        while (start < end) {
            process_next_chunk(in, start, end);
            start += capacity;
        }
    }

    __device__ void store(ComputeT* __restrict__ out, IdxT* __restrict__ out_idx) {
        buffer_.flush_results(out, out_idx);
    }

    __device__ void store_data(DataT* __restrict__ out, IdxT* __restrict__ out_idx) {
        buffer_.flush_results(out, out_idx);
    }

    __device__ void merge(const ComputeT* __restrict__ in, IdxT* __restrict__ in_idx, IdxT start) {
        WaveMergeHelper<capacity, descending, DataT, IdxT>::merge_sorted_range(
            buffer_, in, in_idx, start);
    }

private:
    template <class Input>
    __device__ void process_first_chunk(Input in, IdxT start, IdxT end) {
        IdxT pos = start + buffer_.lane_id;
#pragma unroll
        for (int i = 0; i < buffer_.slots_per_lane; ++i, pos += kWarpSize) {
            if (pos < end) {
                buffer_.priorities[i] = in[pos];
                buffer_.positions[i] = pos;
            }
        }
        sorting::BitonicSort<capacity, !descending, ComputeT, IdxT>::sort(buffer_.priorities,
                                                                          buffer_.positions);
    }

    template <class Input>
    __device__ void process_next_chunk(Input in, IdxT start, IdxT end) {
        IdxT pos = start + buffer_.lane_id;
#pragma unroll
        for (int i = 0; i < buffer_.slots_per_lane; ++i, pos += kWarpSize) {
            temp_priorities_[i] = (pos < end) ? in[pos] : buffer_.sentinel;
            temp_positions_[i] = pos;
        }
        sorting::BitonicSort<capacity, descending, ComputeT, IdxT>::sort(temp_priorities_,
                                                                         temp_positions_);
        merge_sorted_chunks_();
    }

    __device__ void merge_sorted_chunks_() {
#pragma unroll
        for (int i = 0; i < buffer_.slots_per_lane; ++i) {
            if (numeric::is_preferred<descending, ComputeT>(temp_priorities_[i],
                                                            buffer_.priorities[i])) {
                buffer_.priorities[i] = temp_priorities_[i];
                buffer_.positions[i] = temp_positions_[i];
            }
        }
        sorting::BitonicMerge<capacity, !descending, ComputeT, IdxT>::merge(buffer_.priorities,
                                                                            buffer_.positions);
    }

    WaveBuffer<capacity, DataT, IdxT> buffer_;
    static constexpr int slots_per_lane_ = capacity / kWarpSize;
    ComputeT temp_priorities_[slots_per_lane_];
    IdxT temp_positions_[slots_per_lane_];
};

template <int capacity, bool descending, typename DataT, typename IdxT>
struct BlockTopkSort {
    using ComputeT = DataT;

    __device__ BlockTopkSort(IdxT k, ComputeT sentinel, void* lds_buf)
        : wave_topk_(k, sentinel), k_(k), sentinel_(sentinel) {
        const int num_waves = blockDim.x / kWarpSize;
        val = reinterpret_cast<ComputeT*>(lds_buf);
        pos = reinterpret_cast<IdxT*>(
            reinterpret_cast<char*>(lds_buf) +
            utils::round_up_to_multiple_of<16>(num_waves / 2 * sizeof(ComputeT) * k_));
    }

    template <class Input>
    __device__ void operator()(Input in,
                               DataT* __restrict__ out,
                               IdxT* __restrict__ out_idx,
                               IdxT start,
                               IdxT end) {
        sort(in, start, end);
        reduce();
        store(out, out_idx);
    }

    template <class Input>
    __device__ void sort(Input in, IdxT start, IdxT end) {
        int num_waves = blockDim.x / kWarpSize;
        const int wave_id = threadIdx.x / kWarpSize;
        IdxT len_per_wave = (end - start - 1) / num_waves + 1;
        len_per_wave = utils::round_up_to_multiple_of<kWarpSize>(len_per_wave);
        IdxT wave_start = start + wave_id * len_per_wave;
        IdxT wave_end = std::min(wave_start + len_per_wave, end);
        wave_topk_.sort(in, wave_start, wave_end);
    }

    __device__ void reduce() {
        int num_waves = blockDim.x / kWarpSize;
        const int wave_id = threadIdx.x / kWarpSize;
        while (num_waves > 1) {
            int half_num_waves = (num_waves + 1) / 2;
            if (wave_id < num_waves && wave_id >= half_num_waves) {
                int target_wave = wave_id - half_num_waves;
                wave_topk_.store(val + target_wave * k_, pos + target_wave * k_);
            }
            __syncthreads();
            if (wave_id < num_waves / 2) {
                wave_topk_.merge(val, pos, wave_id * k_);
            }
            __syncthreads();
            num_waves = half_num_waves;
        }
    }

    __device__ void store(DataT* __restrict__ out, IdxT* __restrict__ out_idx) {
        if (threadIdx.x < kWarpSize) {
            wave_topk_.store_data(out, out_idx);
        }
    }

private:
    WaveTopkSort<capacity, descending, DataT, IdxT> wave_topk_;
    IdxT k_;
    ComputeT sentinel_;
    ComputeT* val;
    IdxT* pos;
};

inline int calc_lds_size_for_block_wide(int num_wave, int k) {
    int n = std::max<int>(num_wave / 2 * k, num_wave * kWarpSize);
    int base_size = utils::round_up_to_multiple_of<16>(n * static_cast<int>(sizeof(float))) +
                    n * static_cast<int>(sizeof(int32_t));
    return base_size;
}

template <int capacity, bool greater, typename DataT, typename IdxT>
__global__ void __launch_bounds__(kNumThreads, 2) topk_sort_kernel(const DataT* __restrict__ in,
                                                                   int batch_size,
                                                                   IdxT len,
                                                                   IdxT k,
                                                                   DataT* __restrict__ out,
                                                                   IdxT* __restrict__ out_idx,
                                                                   DataT sentinel) {
    extern __shared__ char lds_buf[];
    const int batch_id = blockIdx.x;
    if (batch_id >= batch_size) {
        return;
    }
    BlockTopkSort<capacity, greater, DataT, IdxT> topk(k, sentinel, lds_buf);
    topk(in + static_cast<size_t>(batch_id) * len,
         out + static_cast<size_t>(batch_id) * k,
         out_idx + static_cast<size_t>(batch_id) * k,
         0,
         len);
}

template <bool greater, typename DataT, typename IdxT>
void AdaptiveTopK(int batch_size,
                  IdxT len,
                  IdxT k,
                  const DataT* __restrict__ in,
                  DataT* __restrict__ out,
                  IdxT* __restrict__ out_idx,
                  hipStream_t stream) {
    DataT sentinel = numeric::get_sentinel_value<greater, DataT>();
    int lds_size = calc_lds_size_for_block_wide(kNumWaves, k);
    topk_sort_kernel<kCapacity, greater, DataT, IdxT>
        <<<batch_size, kNumThreads, lds_size, stream>>>(
            in, batch_size, len, k, out, out_idx, sentinel);
    MSA128_HIP_CHECK(hipGetLastError());
}

}  // namespace topk
}  // namespace msa128_stage2
