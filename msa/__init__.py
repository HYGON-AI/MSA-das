__version__ = "1.2.0"

from importlib.util import find_spec

import torch

if find_spec(__name__ + "._msa2") is not None:
    from . import _msa2

if find_spec(__name__ + ".cuda") is not None:
    from .stage3_interface import (
        get_mla_metadata,
        flash_mla_with_kvcache,
        flash_mla_sparse_fwd,
    )
    from .msa_interface import (
        expand_kv_block_indexes_to_token_indices,
        msa128_stage1_page_max,
        msa128_stage2_topk_select,
        msa128_expand_block_indexes,
        msa128_kv_to_kernel_layout,
        prepare_msa128_sparse_token_indices,
        apply_msa_sparse_token_masks,
        remap_logical_tokens_through_page_table,
        packed_q_batch_ids_and_pos,
        build_msa128_page_table_from_kv_indices,
    )
    from .cuda import (
        Verify8PageSelector,
        msa128_paged_prefill,
        msa128_verify8_spans_int8,
        msa2_expand_block_indexes,
        msa2_stage1_block_max_fp8,
        msa2_stage1_compress_fp8,
        msa2_stage2_topk_select,
        msa2_stage3_attention_fp8,
        msa2_stage3_combine_fp8,
        msa2_stage3_num_splits,
    )

__all__ = [
    "get_mla_metadata",
    "flash_mla_with_kvcache",
    "flash_mla_sparse_fwd",
    # MSA 128
    "Verify8PageSelector",
    "msa128_paged_prefill",
    "msa128_verify8_spans_int8",
    "expand_kv_block_indexes_to_token_indices",
    "msa128_stage1_page_max",
    "msa128_stage2_topk_select",
    "msa128_expand_block_indexes",
    "msa128_kv_to_kernel_layout",
    "prepare_msa128_sparse_token_indices",
    "apply_msa_sparse_token_masks",
    "remap_logical_tokens_through_page_table",
    "packed_q_batch_ids_and_pos",
    "build_msa128_page_table_from_kv_indices",
    "msa2_stage1_block_max_fp8",
    "msa2_stage1_compress_fp8",
    "msa2_stage2_topk_select",
    "msa2_expand_block_indexes",
    "msa2_stage3_attention_fp8",
    "msa2_stage3_combine_fp8",
    "msa2_stage3_num_splits",
] if "msa128_stage1_page_max" in globals() else []
