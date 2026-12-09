// MSA expand: kv_block_indexes (16 logical pages) → DSA token indices (2048).
// gfx938 / wave64. One CTA per (q, head) row; coalesced stores of 2048 int32.
// Formula matches flashmla/msa128-expand.md (MSA Stage3 load/mask, written out).

#include <algorithm>
#include <cstdint>
#include <climits>
#include <vector>

#include <hip/hip_runtime.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "api/msa128.h"

namespace {

constexpr int kPage = 128;
constexpr int kMaxPages = 16;
constexpr int kTokenTopk = 2048;
// 4 waves × 64 = 256. Consecutive threads write consecutive token slots.
constexpr int kNumThreads = 256;

__device__ __forceinline__ int find_batch(const int32_t* cu, int nseg, int q_row) {
    // nseg = batch = cu.numel() - 1. Largest b with cu[b] <= q_row.
    int lo = 0;
    int hi = nseg - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (cu[mid] <= q_row) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

__global__ __launch_bounds__(kNumThreads) void expand_kernel(
    const int32_t* __restrict__ pages_in,
    int32_t* __restrict__ tokens_out,
    int n_pages,
    int num_rows,
    int H,
    int s_q,
    int B,
    int s_q_axis,
    int causal,
    const int32_t* __restrict__ qo_offset,
    int qo_is_scalar,
    const int32_t* __restrict__ seqused,
    int seqused_is_scalar,
    const int32_t* __restrict__ page_table,
    int page_table_batch,
    int max_pages,
    const int32_t* __restrict__ kv_indices,
    const int32_t* __restrict__ kv_page_indptr,
    const int32_t* __restrict__ cu_q,
    int batch_q,
    const int32_t* __restrict__ cu_k,
    int batch_k) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    int b = 0;
    int q_pos = 0;
    int q_len_b = 0;

    if (s_q_axis == 1) {
        const int qh = s_q * H;
        b = row / qh;
        const int rem = row - b * qh;
        q_pos = rem / H;
        q_len_b = s_q;
    } else {
        const int q = row / H;
        if (cu_q != nullptr && batch_q > 0) {
            b = find_batch(cu_q, batch_q, q);
            q_pos = q - cu_q[b];
            q_len_b = cu_q[b + 1] - cu_q[b];
        } else {
            b = 0;
            q_pos = q;
            q_len_b = num_rows / H;
        }
    }

    int seqused_b = INT_MAX;
    if (seqused != nullptr) {
        seqused_b = seqused_is_scalar ? seqused[0] : seqused[b];
    } else if (cu_k != nullptr && batch_k > 0) {
        const int bk = (b < batch_k) ? b : (batch_k - 1);
        seqused_b = cu_k[bk + 1] - cu_k[bk];
    }

    int qo_off = 0;
    if (qo_offset != nullptr) {
        qo_off = qo_is_scalar ? qo_offset[0] : qo_offset[b];
    } else if (causal && seqused_b != INT_MAX) {
        qo_off = seqused_b - q_len_b;
    }

    __shared__ int32_t sm_pages[kMaxPages];
    const int32_t* row_pages = pages_in + static_cast<size_t>(row) * n_pages;
    if (threadIdx.x < kMaxPages) {
        sm_pages[threadIdx.x] =
            (threadIdx.x < n_pages) ? row_pages[threadIdx.x] : static_cast<int32_t>(-1);
    }
    __syncthreads();

    int32_t* out = tokens_out + static_cast<size_t>(row) * kTokenTopk;
    for (int t = static_cast<int>(threadIdx.x); t < kTokenTopk; t += kNumThreads) {
        const int i = t / kPage;
        const int o = t % kPage;
        int32_t u = -1;
        const int32_t p = sm_pages[i];
        if (p >= 0) {
            u = p * kPage + o;
            if (u >= seqused_b) {
                u = -1;
            }
            if (causal && u >= 0 && u > q_pos + qo_off) {
                u = -1;
            }
            if (u >= 0) {
                int32_t phys = p;
                bool have_map = false;
                if (page_table != nullptr && max_pages > 0) {
                    have_map = true;
                    if (p < max_pages) {
                        if (page_table_batch > 1) {
                            phys = page_table[static_cast<size_t>(b) * max_pages + p];
                        } else {
                            phys = page_table[p];
                        }
                    } else {
                        phys = -1;
                    }
                } else if (kv_indices != nullptr && kv_page_indptr != nullptr) {
                    have_map = true;
                    const int32_t start = kv_page_indptr[b];
                    phys = kv_indices[start + p];
                }
                if (have_map) {
                    u = (phys < 0) ? -1 : (phys * kPage + o);
                }
            }
        }
        out[t] = u;
    }
}

at::Tensor as_int32_1d(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
    auto x = t.contiguous();
    if (x.scalar_type() != at::kInt) {
        x = x.to(at::kInt);
    }
    return x.reshape(-1);
}

}  // namespace

at::Tensor msa128_expand_block_indexes(
    const at::Tensor& kv_block_indexes,
    bool causal,
    const std::optional<at::Tensor>& qo_offset,
    const std::optional<at::Tensor>& seqused_k,
    const std::optional<at::Tensor>& page_table,
    const std::optional<at::Tensor>& kv_indices,
    const std::optional<at::Tensor>& kv_page_indptr,
    const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k,
    const std::optional<at::Tensor>& output,
    int64_t s_q_axis) {
    TORCH_CHECK(kv_block_indexes.is_cuda(), "kv_block_indexes must be CUDA");
    TORCH_CHECK(kv_block_indexes.scalar_type() == at::kInt, "kv_block_indexes must be int32");
    TORCH_CHECK(kv_block_indexes.dim() >= 2 && kv_block_indexes.dim() <= 4,
                "kv_block_indexes rank must be 2..4");
    const auto pages = kv_block_indexes.contiguous();
    const int n_pages = static_cast<int>(pages.size(-1));
    TORCH_CHECK(n_pages > 0 && n_pages <= kMaxPages,
                "kv_block_indexes last dim must be in 1..16, got ", n_pages);
    TORCH_CHECK(s_q_axis == 0 || s_q_axis == 1, "s_q_axis must be 0 (prefill) or 1 (decode)");

    int B = 1;
    int s_q = 1;
    int H = 1;
    const int nd = pages.dim();
    if (s_q_axis == 1) {
        TORCH_CHECK(nd == 3 || nd == 4, "decode kv_block_indexes must be 3D or 4D");
        B = static_cast<int>(pages.size(0));
        s_q = static_cast<int>(pages.size(1));
        H = (nd == 4) ? static_cast<int>(pages.size(2)) : 1;
    } else {
        if (nd == 2) {
            s_q = static_cast<int>(pages.size(0));
            H = 1;
        } else if (nd == 3) {
            s_q = static_cast<int>(pages.size(0));
            H = static_cast<int>(pages.size(1));
        } else {
            TORCH_CHECK(false, "prefill kv_block_indexes must be 2D or 3D");
        }
    }
    TORCH_CHECK(B > 0 && s_q > 0 && H > 0);
    const int num_rows = B * s_q * H;

    std::vector<int64_t> out_sizes(pages.sizes().begin(), pages.sizes().end());
    out_sizes.back() = kTokenTopk;

    at::Tensor out;
    if (output.has_value() && output->defined() && output->numel() > 0) {
        out = output.value();
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kInt);
        TORCH_CHECK(out.is_contiguous());
        TORCH_CHECK(out.sizes().equals(out_sizes),
                    "output shape mismatch, expected last dim 2048");
    } else {
        out = at::empty(out_sizes, pages.options());
    }

    const auto device = pages.device();
    c10::cuda::CUDAGuard device_guard{device};
    hipStream_t stream = reinterpret_cast<hipStream_t>(at::cuda::getCurrentCUDAStream().stream());

    at::Tensor qo_t, seq_t, pt_t, kvi_t, indptr_t, cuq_t, cuk_t;
    const int32_t* qo_ptr = nullptr;
    int qo_is_scalar = 0;
    const int32_t* seq_ptr = nullptr;
    int seq_is_scalar = 0;
    const int32_t* pt_ptr = nullptr;
    int pt_batch = 0;
    int max_pages = 0;
    const int32_t* kvi_ptr = nullptr;
    const int32_t* indptr_ptr = nullptr;
    const int32_t* cuq_ptr = nullptr;
    int batch_q = 0;
    const int32_t* cuk_ptr = nullptr;
    int batch_k = 0;

    if (qo_offset.has_value() && qo_offset->defined() && qo_offset->numel() > 0) {
        qo_t = as_int32_1d(*qo_offset, "qo_offset");
        qo_ptr = qo_t.data_ptr<int32_t>();
        qo_is_scalar = (qo_t.numel() == 1) ? 1 : 0;
    }
    if (seqused_k.has_value() && seqused_k->defined() && seqused_k->numel() > 0) {
        seq_t = as_int32_1d(*seqused_k, "seqused_k");
        seq_ptr = seq_t.data_ptr<int32_t>();
        seq_is_scalar = (seq_t.numel() == 1) ? 1 : 0;
    }
    if (cu_seqlens_q.has_value() && cu_seqlens_q->defined() && cu_seqlens_q->numel() >= 2) {
        cuq_t = as_int32_1d(*cu_seqlens_q, "cu_seqlens_q");
        cuq_ptr = cuq_t.data_ptr<int32_t>();
        batch_q = static_cast<int>(cuq_t.numel() - 1);
    }
    if (cu_seqlens_k.has_value() && cu_seqlens_k->defined() && cu_seqlens_k->numel() >= 2) {
        cuk_t = as_int32_1d(*cu_seqlens_k, "cu_seqlens_k");
        cuk_ptr = cuk_t.data_ptr<int32_t>();
        batch_k = static_cast<int>(cuk_t.numel() - 1);
    }

    if (page_table.has_value() && page_table->defined() && page_table->numel() > 0) {
        TORCH_CHECK(page_table->is_cuda(), "page_table must be CUDA");
        TORCH_CHECK(page_table->dim() == 1 || page_table->dim() == 2,
                    "page_table must be 1D or 2D");
        pt_t = page_table->contiguous();
        if (pt_t.scalar_type() != at::kInt) {
            pt_t = pt_t.to(at::kInt);
        }
        pt_ptr = pt_t.data_ptr<int32_t>();
        if (pt_t.dim() == 1) {
            pt_batch = 1;
            max_pages = static_cast<int>(pt_t.size(0));
        } else {
            pt_batch = static_cast<int>(pt_t.size(0));
            max_pages = static_cast<int>(pt_t.size(1));
        }
    } else if (kv_indices.has_value() && kv_indices->defined() && kv_indices->numel() > 0) {
        kvi_t = as_int32_1d(*kv_indices, "kv_indices");
        kvi_ptr = kvi_t.data_ptr<int32_t>();
        if (kv_page_indptr.has_value() && kv_page_indptr->defined() &&
            kv_page_indptr->numel() >= 2) {
            indptr_t = as_int32_1d(*kv_page_indptr, "kv_page_indptr");
        } else if (cuk_ptr != nullptr && batch_k > 0) {
            auto kv_lens = cuk_t.slice(0, 1) - cuk_t.slice(0, 0, cuk_t.size(0) - 1);
            auto n_pg = at::div(kv_lens + (kPage - 1), kPage, "trunc").to(at::kInt);
            indptr_t = at::zeros({n_pg.size(0) + 1}, n_pg.options());
            indptr_t.slice(0, 1).copy_(n_pg.cumsum(0).to(at::kInt));
        } else {
            TORCH_CHECK(false,
                        "kv_indices requires kv_page_indptr or cu_seqlens_k");
        }
        indptr_ptr = indptr_t.data_ptr<int32_t>();
    }

    expand_kernel<<<num_rows, kNumThreads, 0, stream>>>(
        pages.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(),
        n_pages,
        num_rows,
        H,
        s_q,
        B,
        static_cast<int>(s_q_axis),
        causal ? 1 : 0,
        qo_ptr,
        qo_is_scalar,
        seq_ptr,
        seq_is_scalar,
        pt_ptr,
        pt_batch,
        max_pages,
        kvi_ptr,
        indptr_ptr,
        cuq_ptr,
        batch_q,
        cuk_ptr,
        batch_k);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "msa128_expand_block_indexes launch failed");
    return out;
}
