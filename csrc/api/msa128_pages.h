#pragma once

#include <climits>

#include "common.h"
#include "msa128.h"

namespace msa128::stage3 {

inline PageMap check_page_map(
    const Arch& arch, bool paged, const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& indices,
    const std::optional<at::Tensor>& k_end, const std::optional<at::Tensor>& table,
    const std::optional<at::Tensor>& indptr, const std::optional<at::Tensor>& cu_q) {
    if (!paged) {
        TORCH_CHECK(!k_end && !table && !indptr && !cu_q,
                    "MSA page metadata requires Top16 page indices");
        return {};
    }

    TORCH_CHECK(arch.is_gfx938(), "MSA Top16 attention requires gfx938");
    const bool decode = q.dim() == 4;
    const int64_t rows = q.numel() / (64 * 128);
    const int64_t tokens = k.numel() / (k.size(-2) * 128);
    TORCH_CHECK(k_end && k_end->dim() == 1 && k_end->numel() == rows,
                "MSA Top16 attention requires k_end[total_q]");
    TORCH_CHECK(!cu_q || (cu_q->dim() == 1 && cu_q->numel() >= 2),
                "cu_seqlens_q must contain batch + 1 offsets");
    const int64_t batch = decode ? q.size(0) : (cu_q ? cu_q->numel() - 1 : 1);
    TORCH_CHECK(tokens > 0 && tokens <= INT_MAX && batch > 0 && batch <= INT_MAX &&
                    q.numel() <= INT_MAX && (!decode || (batch <= 65535 && q.size(1) > 0 && k.size(1) == 128)),
                "Invalid MSA page attention shape (expected 128 tokens per page)");
    for (const auto* t : {&k_end, &cu_q, &indptr, &table}) {
        if (!*t) continue;
        TORCH_CHECK((*t)->device() == q.device() && (*t)->scalar_type() == at::kInt &&
                        (*t)->numel() <= INT_MAX &&
                        ((*t)->is_contiguous() || (t == &table && (*t)->dim() == 2 && (*t)->stride(-1) == 1)),
                    "Page metadata must be int32 on the Q device with contiguous rows");
    }
    TORCH_CHECK(indices.is_contiguous(), "Top16 indices must be contiguous");
    // The MLS descriptors load aligned 128-element vectors. Contiguous views
    // with a nonzero storage offset are not necessarily aligned.
    for (const at::Tensor* t : {&q, &k, &v}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                    "MSA page attention requires 16-byte aligned Q/K/V addresses");
        for (int i = 0; i + 1 < t->dim(); ++i) {
            TORCH_CHECK(t->stride(i) <= INT_MAX && (t->stride(i) * t->element_size()) % 16 == 0,
                        "MSA page attention requires 16-byte aligned Q/K/V strides");
        }
        TORCH_CHECK(t->stride(-2) <= INT_MAX / 64,
                    "MSA page attention head stride is too large");
        if (t != &q) {
            TORCH_CHECK(t->stride(-3) > 0 && t->stride(-3) <= INT_MAX / (128 * t->element_size()),
                        "MSA page attention requires a valid KV row stride within each page");
        }
    }

    PageMap p;
    if (k.dim() == 4 && k.size(0) > 1) {
        // A transposed [page, head, token, D] view has more than 128 row
        // strides per page. Keep the original allocation even for Prefill.
        const int64_t span = k.stride(0) / k.stride(1);
        TORCH_CHECK(span >= 128 && span * k.stride(1) == k.stride(0) &&
                        span * v.stride(1) == v.stride(0) &&
                        (k.size(0) - 1) * span <= INT_MAX - 127,
                    "MSA requires matching K/V page strides in token rows");
        p.page_rows = static_cast<int>(span);
    }
    p.k_end = k_end->data_ptr<int>();
    p.batch = static_cast<int>(batch);
    p.cu_q = cu_q ? cu_q->data_ptr<int>() : nullptr;
    if (indptr) {
        TORCH_CHECK(table && table->dim() == 1 && indptr->dim() == 1 &&
                        indptr->numel() == batch + 1,
                    "Flat KV pages require kv_page_indptr[batch + 1]");
        p.indptr = indptr->data_ptr<int>();
    } else if (table) {
        TORCH_CHECK(table->dim() == 2 && table->size(0) == batch,
                    "page_table must be [batch, pages], pass cu_seqlens_q for packed Q");
        p.stride = int64_stride_to_int(table->stride(0));
    }
    if (table) {
        TORCH_CHECK(table->numel() > 0 && table->stride(-1) == 1,
                    "Page table must have nonempty contiguous rows");
        p.width = static_cast<int>(table->size(-1));
        p.table = table->data_ptr<int>();
    }
    return p;
}

}  // namespace msa128::stage3
