#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <hip/hip_runtime.h>
#include <hipcub/block/block_radix_sort.hpp>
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

using Key = unsigned long long;
constexpr Key nan_key = ~Key{0};

__device__ Key rank_key(uint32_t bits, int id) {
    if ((bits & 0x7fffffffU) > 0x7f800000U) return nan_key;
    return (Key(ordered(bits)) << 16) | (65535 - id);
}

// Sort two 64-lane waves of block IDs. Only the distance-64 stage crosses waves.
__device__ void store_sorted_ids(int* scratch, int id, int* out) {
    const int t = threadIdx.x;
    if (t < k) {
        for (int width = 2; width <= 64; width <<= 1)
            for (int step = width >> 1; step; step >>= 1) {
                int peer = __shfl_xor(id, step, 64);
                id = bool(t & width) == bool(t & step) ? min(id, peer) : max(id, peer);
            }
        scratch[t] = id;
    }
    __syncthreads();
    if (t < k) {
        int peer = scratch[t ^ 64];
        id = t < 64 ? min(id, peer) : max(id, peer);
        for (int step = 32; step; step >>= 1) {
            peer = __shfl_xor(id, step, 64);
            id = (t & step) ? max(id, peer) : min(id, peer);
        }
        out[t] = id;
    }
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

// A sampled pivot only bounds the survivor pool. If its exact size is outside
// [need,capacity], use the streaming selector over the original scores.
__device__ bool sampled_select(Pool& pool, const float* row_scores, int init, int end, int need) {
    const int tid = threadIdx.x;
    const int n = end-init, lane = tid%64;
    using ProbeSort = hipcub::BlockRadixSort<Key, threads, 1>;
    __shared__ typename ProbeSort::TempStorage probe_storage;
    const int sample_id = init + tid*n/threads;
    Key sample[1] = {rank_key(__float_as_uint(row_scores[sample_id]), sample_id)};
    ProbeSort(probe_storage).SortDescending(sample, 0, 48);
    const int rank = min(threads-1, (need*threads+n-1)/n + 2);
    if (tid == rank) {
        pool.cut_score = uint32_t(sample[0] >> 16);
        pool.cut_id = 65535 - int(sample[0] & 65535);
    }
    __syncthreads();
    const Key pivot = (Key(pool.cut_score) << 16) | (65535 - pool.cut_id);
    bool invalid = false;
    for (int base = init; base < end; base += threads) {
        const int id = base + tid;
        Key item = id < end ? rank_key(__float_as_uint(row_scores[id]), id) : 0;
        invalid |= item == nan_key;
        const bool keep = item >= pivot && id < end && item != nan_key;
        unsigned long long hits = __ballot(keep);
        if (hits) {
            int slot = 0;
            if (!lane) slot = atomicAdd(&pool.count, __popcll(hits));
            slot = __shfl(slot, 0, 64) + __popcll(hits & ((1ull << lane) - 1));
            if (keep && slot < capacity) pool.items[slot] = {uint32_t(item >> 16), id};
        }
    }
    if (__ballot(invalid) && !lane) atomicExch(&pool.invalid, 1);
    __syncthreads();
    return pool.invalid || (pool.count >= need && pool.count <= capacity);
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
    bool selected = false;
    if (v-init-local >= 2*batch) {
        selected = sampled_select(pool, scores+row*stride, init, v-local, need);
        const int n = pool.count;
        __syncthreads();
        if (pool.invalid) {
            if (tid < k) out[tid] = -1;
            if (tid == 0) lengths[row] = -2;
            return;
        }
        if (selected && n > need) compact(pool, n, need);
        if (!selected && tid == 0) pool.count = 0;
        __syncthreads();
    }
    bool has_cut = false;
    for (int base = init; !selected && base < v-local; base += batch) {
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
    int id = tid < init ? tid : (tid < init+need ? pool.items[tid-init].id : v-k+tid);
    store_sorted_ids(pool.ids, id, out);
    if (tid == 0) lengths[row] = k;
}

// Small batches cannot occupy both dies with one block per row. Keep the 128
// best keys per independent segment. Every global winner is a local winner.
template<int Items>
__global__ void select_segments(const float* scores, const int* visible, int64_t stride,
                                int columns, int init, int local, Key* workspace) {
    const int row = blockIdx.y, tile = blockIdx.x, v = visible[row];
    if (v <= k || v > columns) return;
    using Sort = hipcub::BlockRadixSort<Key, threads, Items>;
    __shared__ typename Sort::TempStorage storage;
    Key keys[Items];
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        int id = tile*threads*Items + j*threads + threadIdx.x;
        keys[j] = (id >= init && id < v-local)
            ? rank_key(__float_as_uint(scores[int64_t(row)*stride+id]), id) : 0;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys, 0, 48);
    if (threadIdx.x < k)
        workspace[(int64_t(row)*gridDim.x + tile)*k + threadIdx.x] = keys[0];
}

template<int Items>
__global__ void merge_segments(const Key* workspace, const int* visible, int columns, int tiles,
                               int init, int local, int* ids, int* lengths) {
    const int row = blockIdx.x, tid = threadIdx.x, v = visible[row], need = k-init-local;
    int* out = ids + int64_t(row)*k;
    if (v <= k || v > columns) {
        const bool valid = v >= 0 && v <= columns;
        if (tid < k) out[tid] = valid && tid < v ? tid : -1;
        if (!tid) lengths[row] = valid ? v : -1;
        return;
    }
    using Sort = hipcub::BlockRadixSort<Key, threads, Items>;
    __shared__ typename Sort::TempStorage storage;
    __shared__ int slots[k], invalid;
    Key keys[Items];
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        int slot = j*threads + tid;
        keys[j] = slot < tiles*k ? workspace[int64_t(row)*tiles*k+slot] : 0;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys, 0, 48);
    if (!tid) invalid = keys[0] == nan_key;
    if (tid < need) slots[init+tid] = 65535 - int(keys[0] & 65535);
    __syncthreads();
    if (invalid) {
        if (tid < k) out[tid] = -1;
        if (!tid) lengths[row] = -2;
        return;
    }
    int id = tid < init ? tid : (tid < init+need ? slots[tid] : v-k+tid);
    // Both waves read the staged dynamic IDs before the sorter reuses slots.
    __syncthreads();
    store_sorted_ids(slots, id, out);
    if (!tid) lengths[row] = k;
}

template<bool VectorStore>
__global__ void expand_rows(const int* ids, const int* lengths, int* tokens) {
    const int64_t row = blockIdx.x;
    if constexpr (VectorStore) {
        // Each set of four lanes expands one block into four adjacent int4s.
        auto* dest = reinterpret_cast<int4*>(tokens+row*k*16);
        const int length = lengths[row];
        #pragma unroll
        for (int q = 0; q < k*4; q += threads) {
            int i = threadIdx.x+q, slot = i/4;
            int id = slot < length ? ids[row*k+slot] : -1;
            bool valid = static_cast<unsigned>(id) < 65536U;
            int base = valid ? id*16 + (i%4)*4 : 0;
            dest[i] = valid
                    ? make_int4(base,base+1,base+2,base+3) : make_int4(-1,-1,-1,-1);
        }
        return;
    }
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
    const int columns = int(scores.size(1));
    if (rows <= 8 && columns >= 8192 && init+local < k) {
        const int items = columns > 32768 ? 8 : 4;
        const int tiles = (columns + items*threads-1)/(items*threads);
        auto work = at::empty({rows,tiles,k},scores.options().dtype(at::kLong));
        auto* temp = reinterpret_cast<Key*>(work.data_ptr<int64_t>());
        dim3 grid(tiles,rows);
        if (items == 4)
            select_segments<4><<<grid,threads,0,stream>>>(scores.data_ptr<float>(),visible.data_ptr<int>(),
                scores.stride(0),columns,init,local,temp);
        else
            select_segments<8><<<grid,threads,0,stream>>>(scores.data_ptr<float>(),visible.data_ptr<int>(),
                scores.stride(0),columns,init,local,temp);
        check_launch();
        if (tiles <= 16)
            merge_segments<8><<<rows,threads,0,stream>>>(temp,visible.data_ptr<int>(),columns,tiles,
                init,local,ids.data_ptr<int>(),lengths.data_ptr<int>());
        else
            merge_segments<16><<<rows,threads,0,stream>>>(temp,visible.data_ptr<int>(),columns,tiles,
                init,local,ids.data_ptr<int>(),lengths.data_ptr<int>());
        check_launch();
        return;
    }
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
    if ((reinterpret_cast<uintptr_t>(tokens.data_ptr<int>()) & 15) == 0)
        expand_rows<true><<<rows,threads,0,stream>>>(ids.data_ptr<int>(),lengths.data_ptr<int>(),tokens.data_ptr<int>());
    else
        expand_rows<false><<<rows,threads,0,stream>>>(ids.data_ptr<int>(),lengths.data_ptr<int>(),tokens.data_ptr<int>());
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
