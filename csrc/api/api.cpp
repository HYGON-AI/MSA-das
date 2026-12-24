#include <pybind11/pybind11.h>

#include "sparse_fwd.h"
#include "sparse_decode.h"
#include "msa128.h"
#include "msa128_verify.h"
#include "gfx93/msa2/stage1/common/msa2_stage1.h"
#include "gfx93/msa2/stage2/msa2_stage2.h"
#include "gfx93/msa2/stage3/common/msa2_stage3.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "MSA 128/128";
    m.def("msa128_verify8_spans_int8", &msa128::verify8_spans_int8,
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
          pybind11::arg("spans"), pybind11::arg("scale"), pybind11::arg("p_scale") = pybind11::none(),
          "scale dequantizes Q/K/V. p_scale multiplies softmax weights before FP8 packing "
          "and defaults to 1. Pass p_scale=scale to reproduce the shared-scale path.");
    using msa128::Verify8PageSelector;
    pybind11::class_<Verify8PageSelector>(m, "Verify8PageSelector", pybind11::module_local(),
        "select and select_scores reuse the same output buffer. Clone the result before "
        "the next call to retain it. Use a separate selector for each concurrent stream.")
        .def(pybind11::init<at::Tensor, at::Tensor, at::Tensor, int64_t>(),
             pybind11::arg("ends"), pybind11::arg("page_ids"), pybind11::arg("scale"),
             pybind11::arg("pages_per_request"))
        .def("select", &Verify8PageSelector::select)
        .def("select_scores", &Verify8PageSelector::select_scores);
    m.def("msa128_paged_prefill", &msa128::stage3::paged_prefill,
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
          pybind11::arg("selected"), pybind11::arg("k_end"),
          pybind11::arg("cu_q"), pybind11::arg("page_table"), pybind11::arg("sm_scale"),
          pybind11::arg("q_scale"), pybind11::arg("k_scale"),
          pybind11::arg("v_scale"), pybind11::arg("p_scale"));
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
        "msa2_stage1_compress_fp8",
        &msa2_stage1_compress_fp8,
        "Pool and quantize new index K into the Q8K8 cache; return the next raw K tail.",
        pybind11::arg("index_k"), pybind11::arg("compress_query"),
        pybind11::arg("cu_seqlens_k"), pybind11::arg("past_lens"),
        pybind11::arg("page_table"), pybind11::arg("raw_tail"),
        pybind11::arg("k_cache"), pybind11::arg("k_scale"),
        pybind11::arg("max_new_tokens") = -1
    );
    m.def(
        "msa2_stage1_block_max_fp8",
        &msa2_stage1_block_max_fp8,
        "Return Q8K8 block scores and the visible block count of each query.",
        pybind11::arg("q"), pybind11::arg("k_cache"), pybind11::arg("k_scale"),
        pybind11::arg("cu_seqlens_q"), pybind11::arg("seq_lens"), pybind11::arg("page_table"),
        pybind11::arg("max_kv_len") = -1, pybind11::arg("sm_scale") = 0.08838834764831845f,
        pybind11::arg("init_blocks") = 1, pybind11::arg("local_blocks") = 9,
        pybind11::arg("is_prefill") = true
    );
    m.def(
        "msa2_stage2_topk_select",
        &msa2_stage2_topk_select,
        "Select exact Top128 logical blocks from the Stage1 FP32 scores.",
        pybind11::arg("score"), pybind11::arg("visible_blocks"),
        pybind11::arg("init_blocks") = 1, pybind11::arg("local_blocks") = 9,
        pybind11::arg("out_indices") = pybind11::none(), pybind11::arg("out_lengths") = pybind11::none()
    );
    m.def(
        "msa2_expand_block_indexes",
        &msa2_expand_block_indexes,
        "Expand logical blocks into causal physical token indices using the main KV page table.",
        pybind11::arg("indices"), pybind11::arg("lengths"), pybind11::arg("cu_seqlens_q"),
        pybind11::arg("seq_lens"), pybind11::arg("main_page_table")
    );
    m.def(
        "msa2_stage3_num_splits",
        &msa2_stage3_num_splits,
        "Choose the gfx938 Stage3 KV split count from packed rows, batch and per-request KV capacity.",
        pybind11::arg("rows"), pybind11::arg("batch"), pybind11::arg("kv_tokens") = 2048
    );
    m.def(
        "msa2_stage3_attention_fp8",
        &msa2_stage3_attention_fp8,
        "Run gfx938 sparse Q8KV8 attention. num_splits=0 selects automatically, 1/2/4/8/16 override it.",
        pybind11::arg("q"), pybind11::arg("kv"), pybind11::arg("indices"), pybind11::arg("lengths"),
        pybind11::arg("cu_seqlens_q"), pybind11::arg("seq_lens"),
        pybind11::arg("q_scale"), pybind11::arg("k_scale"), pybind11::arg("v_scale"),
        pybind11::kw_only(), pybind11::arg("page_table") = pybind11::none(),
        pybind11::arg("kv_indptr") = pybind11::none(), pybind11::arg("p_scale") = pybind11::none(),
        pybind11::arg("sm_scale") = 0.0625f, pybind11::arg("num_splits") = 0,
        pybind11::arg("return_lse") = false, pybind11::arg("out") = pybind11::none(),
        pybind11::arg("out_lse") = pybind11::none(), pybind11::arg("partial_o") = pybind11::none(),
        pybind11::arg("partial_lse") = pybind11::none()
    );
    m.def(
        "msa2_stage3_combine_fp8",
        &msa2_stage3_combine_fp8,
        "Combine FP32 normalized attention partials using their natural-log LSE.",
        pybind11::arg("partial_o"), pybind11::arg("partial_lse"), pybind11::kw_only(),
        pybind11::arg("return_lse") = false, pybind11::arg("out") = pybind11::none(),
        pybind11::arg("out_lse") = pybind11::none()
    );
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
