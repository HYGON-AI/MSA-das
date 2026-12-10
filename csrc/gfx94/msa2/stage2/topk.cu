#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>

namespace msa2_stage2 {

constexpr int k = 128;
constexpr int threads = 256;
constexpr int batch = 1024;
constexpr int slack = 256;
constexpr int capacity = k + batch + slack;

struct Pair {
    uint32_t score;
    int id;
};
struct Pool {
    Pair items[capacity];
    Pair winners[k];
    int ids[k], histogram[16], wave_counts[4];
    uint32_t prefix, cut_score;
    int rank, cut_id, count, invalid;
};

__device__ uint32_t ordered(uint32_t bits) {
    if ((bits & 0x7fffffffU) == 0) bits = 0;
    return bits & 0x80000000U ? ~bits : bits ^ 0x80000000U;
}

// Every wave participates, including threads with zero hits.
__device__ int reserve(Pool& pool, int hits) {
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int inclusive = hits;
    for (int d = 1; d < 64; d *= 2) {
        int neighbor = __shfl_up(inclusive, d, 64);
        if (lane >= d) inclusive += neighbor;
    }
    if (lane == 63) pool.wave_counts[wave] = inclusive;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < 4; ++i) {
            int n = pool.wave_counts[i];
            pool.wave_counts[i] = pool.count;
            pool.count += n;
        }
    }
    __syncthreads();
    return pool.wave_counts[wave] + inclusive - hits;
}

// Descending score, then descending complemented ID (16 bits cover all rows).
template<bool IdPass>
__device__ void radix_boundary(Pool& pool, int count) {
    uint32_t mask = 0;
    for (int shift = IdPass ? 12 : 28; shift >= 0; shift -= 4) {
        if (threadIdx.x < 16) pool.histogram[threadIdx.x] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += threads) {
            Pair p = pool.items[i];
            if (IdPass && p.score != pool.cut_score) continue;
            uint32_t key = IdPass ? (0xffffU - p.id) : p.score;
            if ((key & mask) == pool.prefix)
                atomicAdd(&pool.histogram[(key >> shift) & 15U], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int digit = 15; digit >= 0; --digit) {
                if (pool.rank <= pool.histogram[digit]) {
                    pool.prefix |= uint32_t(digit) << shift;
                    break;
                }
                pool.rank -= pool.histogram[digit];
            }
        }
        __syncthreads();
        mask |= 15U << shift;
    }
}

__device__ void compact(Pool& pool, int count, int need) {
    if (threadIdx.x == 0) {
        pool.prefix = 0;
        pool.rank = need;
    }
    __syncthreads();
    radix_boundary<false>(pool, count);
    if (threadIdx.x == 0) {
        pool.cut_score = pool.prefix;
        pool.prefix = 0;
    }
    __syncthreads();
    radix_boundary<true>(pool, count);
    if (threadIdx.x == 0) {
        pool.cut_id = 0xffffU - pool.prefix;
        pool.count = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += threads) {
        Pair p = pool.items[i];
        if (p.score > pool.cut_score || (p.score == pool.cut_score && p.id <= pool.cut_id))
            pool.winners[atomicAdd(&pool.count, 1)] = p;
    }
    __syncthreads();
    if (threadIdx.x < need) pool.items[threadIdx.x] = pool.winners[threadIdx.x];
    __syncthreads();
}

__global__ void select_rows(const float* scores, const int* visible, int64_t stride,
                            int columns, int init, int local, int* indices, int* lengths) {
    __shared__ Pool pool;
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    int* out = indices + row*k;
    const int v = visible[row];
    const int need = k-init-local;
    if (v < 0 || v > columns || v <= k || need == 0) {
        const bool invalid = v < 0 || v > columns;
        if (tid < k)
            out[tid] = invalid || tid >= v ? -1 : (v <= k || tid < init ? tid : v-k+tid);
        if (tid == 0) lengths[row] = invalid ? -1 : min(v,k);
        return;
    }
    if (tid == 0) { pool.count = 0; pool.invalid = 0; }
    __syncthreads();
    bool has_cut = false;
    for (int base = init; base < v-local; base += batch) {
        Pair candidates[4];
        unsigned mask = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = base+j*threads+tid;
            if (id >= v-local) continue;
            uint32_t bits = __float_as_uint(scores[row*stride+id]);
            if ((bits & 0x7fffffffU) > 0x7f800000U) {
                atomicExch(&pool.invalid, 1);
                continue;
            }
            Pair p{ordered(bits), id};
            candidates[j] = p;
            if (!has_cut || p.score > pool.cut_score || (p.score == pool.cut_score && id < pool.cut_id))
                mask |= 1U << j;
        }
        int pos = reserve(pool, __popc(mask));
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (mask & (1U << j)) pool.items[pos++] = candidates[j];
        __syncthreads();
        if (pool.invalid) {
            if (tid < k) out[tid] = -1;
            if (tid == 0) lengths[row] = -2;
            return;
        }
        const int n = pool.count;
        __syncthreads(); // all waves snapshot n before compact reuses the counter
        if (n >= need+slack || (base+batch >= v-local && n > need)) {
            compact(pool, n, need);
            has_cut = true;
        }
    }
    if (tid < k) {
        if (tid < init) pool.ids[tid] = tid;
        else if (tid < init+need) pool.ids[tid] = pool.items[tid-init].id;
        else pool.ids[tid] = v-k+tid;
    }
    __syncthreads();
    for (int width = 2; width <= k; width *= 2) {
        for (int distance = width/2; distance; distance /= 2) {
            int peer = tid ^ distance;
            if (tid < k && tid < peer) {
                int a = pool.ids[tid], b = pool.ids[peer];
                if ((tid & width) ? a < b : a > b) {
                    pool.ids[tid] = b;
                    pool.ids[peer] = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid < k) out[tid] = pool.ids[tid];
    if (tid == 0) lengths[row] = k;
}

__global__ void expand_rows(const int* ids, const int* lengths, int* tokens) {
    const int64_t row = blockIdx.x;
    for (int i = threadIdx.x; i < k*16; i += threads) {
        int slot = i/16;
        int id = slot < lengths[row] ? ids[row*k+slot] : -1;
        tokens[row*k*16+i] = id >= 0 && id < 65536 ? id*16+(i%16) : -1;
    }
}

void check_int(const at::Tensor& t, const at::Device& device, at::IntArrayRef shape) {
    TORCH_CHECK(t.device()==device && t.scalar_type()==at::kInt && t.is_contiguous()
                && t.sizes()==shape, "Expected contiguous int32 tensor of shape ",shape," on ",device);
}
void check_launch() {
    auto error = hipGetLastError();
    TORCH_CHECK(error==hipSuccess, "Stage2 launch: ",hipGetErrorString(error));
}
void select_out(const at::Tensor& scores, const at::Tensor& visible, int64_t init,
                int64_t local, at::Tensor ids, at::Tensor lengths) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type()==at::kFloat && scores.dim()==2
                && scores.stride(1)==1 && scores.size(1)<=65536 && scores.size(0)<=INT_MAX,
                "Expected device float32 scores[R,S] with contiguous columns, S<=65536");
    TORCH_CHECK(init>=0 && init<k && local>0 && local<=k-init, "Invalid forced block counts");
    auto rows = scores.size(0);
    check_int(visible,scores.device(),{rows});
    check_int(ids,scores.device(),{rows,k});
    check_int(lengths,scores.device(),{rows});
    for (auto* dst : {&ids,&lengths}) {
        at::assert_no_overlap(*dst,scores);
        at::assert_no_overlap(*dst,visible);
    }
    at::assert_no_overlap(ids,lengths);
    if (!rows) return;
    c10::cuda::CUDAGuard guard(scores.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    select_rows<<<rows,threads,0,stream>>>(scores.data_ptr<float>(),visible.data_ptr<int>(),
        scores.stride(0),scores.size(1),init,local,ids.data_ptr<int>(),lengths.data_ptr<int>());
    check_launch();
}
void expand_out(const at::Tensor& ids, const at::Tensor& lengths, at::Tensor tokens) {
    TORCH_CHECK(ids.is_cuda() && ids.dim()==2 && ids.size(0)<=INT_MAX, "Invalid block ID tensor");
    auto rows = ids.size(0);
    check_int(ids,ids.device(),{rows,k});
    check_int(lengths,ids.device(),{rows});
    check_int(tokens,ids.device(),{rows,k*16});
    at::assert_no_overlap(tokens,ids);
    at::assert_no_overlap(tokens,lengths);
    if (!rows) return;
    c10::cuda::CUDAGuard guard(ids.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    expand_rows<<<rows,threads,0,stream>>>(ids.data_ptr<int>(),lengths.data_ptr<int>(),tokens.data_ptr<int>());
    check_launch();
}
} // namespace msa2_stage2

TORCH_LIBRARY_FRAGMENT(msa2, m) {
    m.def("stage2_select_out(Tensor scores, Tensor visible, int init_blocks, int local_blocks, Tensor(a!) ids, Tensor(b!) lengths) -> ()");
    m.def("stage2_expand_out(Tensor ids, Tensor lengths, Tensor(a!) tokens) -> ()");
}
TORCH_LIBRARY_IMPL(msa2, CUDA, m) {
    m.impl("stage2_select_out", TORCH_FN(msa2_stage2::select_out));
    m.impl("stage2_expand_out", TORCH_FN(msa2_stage2::expand_out));
}
