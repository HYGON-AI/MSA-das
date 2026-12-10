#include <pybind11/pybind11.h>

#include "sparse_fwd.h"
#include "sparse_decode.h"
#include "msa128.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "MSA 128/128";
    m.def(
        "sparse_decode_fwd",
        &sparse_attn_decode_interface,
        pybind11::arg("q"),
        pybind11::arg("kv"),
        pybind11::arg("indices"),
        pybind11::arg("topk_length") = pybind11::none(),
        pybind11::arg("attn_sink") = pybind11::none(),
        pybind11::arg("tile_scheduler_metadata") = pybind11::none(),
        pybind11::arg("num_splits") = pybind11::none(),
        pybind11::arg("extra_kv") = pybind11::none(),
        pybind11::arg("extra_indices") = pybind11::none(),
        pybind11::arg("extra_topk_length") = pybind11::none(),
        pybind11::arg("d_v") = 128,
        pybind11::arg("sm_scale") = 0.0f,
        // MSA 128 only.
        pybind11::arg("v") = pybind11::none(),
        pybind11::arg("q_scale") = pybind11::none(),
        pybind11::arg("k_scale") = pybind11::none(),
        pybind11::arg("v_scale") = pybind11::none(),
        pybind11::arg("p_scale") = pybind11::none()
    );
    m.def(
        "sparse_prefill_fwd",
        &sparse_attn_prefill_interface,
        pybind11::arg("q"),
        pybind11::arg("kv"),
        pybind11::arg("indices"),
        pybind11::arg("sm_scale"),
        pybind11::arg("d_v"),
        pybind11::arg("attn_sink") = pybind11::none(),
        pybind11::arg("topk_length") = pybind11::none(),
        // MSA 128 only: separate V tensor and per-tensor fp8 scales.
        pybind11::arg("v") = pybind11::none(),
        pybind11::arg("q_scale") = pybind11::none(),
        pybind11::arg("k_scale") = pybind11::none(),
        pybind11::arg("v_scale") = pybind11::none(),
        pybind11::arg("p_scale") = pybind11::none()
    );

    // MSA 128 pass: Stage1 / Stage2 / Expand. Stage3 rides on
    // sparse_prefill_fwd / sparse_decode_fwd, so it needs no new binding.
    m.attr("MSA128_STAGE2_LIVE_BOUNDS") = true;
    m.attr("MSA128_PASS_LAYOUT") = "msa128";
    m.def(
        "msa128_stage1_page_max",
        &msa128_stage1_page_max,
        pybind11::arg("q"),
        pybind11::arg("k"),
        pybind11::arg("k_end") = pybind11::none(),
        pybind11::arg("causal") = true,
        pybind11::arg("qo_offset") = -1,
        pybind11::arg("qo_segment_lens") = pybind11::none(),
        pybind11::arg("kv_segment_lens") = pybind11::none(),
        pybind11::arg("qo_offset_tensor") = pybind11::none(),
        pybind11::arg("kv_indices") = pybind11::none(),
        pybind11::arg("max_kv_len") = -1,
        pybind11::arg("q_scale") = std::nullopt,
        pybind11::arg("k_scale") = std::nullopt,
        pybind11::arg("is_prefill") = true,
        pybind11::arg("is_decode") = false,
        pybind11::arg("is_verify") = false
    );
    m.def("msa128_stage1_fp8_profile", &msa128_stage1_fp8_profile, pybind11::arg("reset") = true);
    m.def(
        "msa128_stage2_topk_select",
        &msa128_stage2_topk_select,
        pybind11::arg("max_score"),
        pybind11::arg("topk") = 16,
        pybind11::arg("num_valid_pages") = -1,
        pybind11::arg("force_begin_blocks") = 0,
        pybind11::arg("force_end_blocks") = 0,
        pybind11::arg("output") = pybind11::none(),
        pybind11::arg("k_end") = pybind11::none()
    );
    m.def(
        "msa128_expand_block_indexes",
        &msa128_expand_block_indexes,
        pybind11::arg("kv_block_indexes"),
        pybind11::arg("causal") = true,
        pybind11::arg("qo_offset") = pybind11::none(),
        pybind11::arg("seqused_k") = pybind11::none(),
        pybind11::arg("page_table") = pybind11::none(),
        pybind11::arg("kv_indices") = pybind11::none(),
        pybind11::arg("kv_page_indptr") = pybind11::none(),
        pybind11::arg("cu_seqlens_q") = pybind11::none(),
        pybind11::arg("cu_seqlens_k") = pybind11::none(),
        pybind11::arg("output") = pybind11::none(),
        pybind11::arg("s_q_axis") = 0
    );
}
