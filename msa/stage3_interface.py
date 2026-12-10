from typing import Optional, Tuple
import dataclasses
import functools

import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

import msa.cuda as msa_cuda

from msa.msa_interface import msa128_kv_to_kernel_layout, _MSA_BLOCK_SIZE


@dataclasses.dataclass
class FlashMLASchedMeta:
    """Scheduling state shared by compatible MSA decode calls."""

    @dataclasses.dataclass
    class Config:
        b: int
        s_q: int
        h_q: int
        page_block_size: int
        h_k: int
        d_qk: int
        d_v: int

        causal: bool
        is_fp8_kvcache: bool
        topk: int

    have_initialized: bool = False

    config: Optional[Config] = None

    tile_scheduler_metadata: Optional[torch.Tensor] = None
    num_splits: Optional[torch.Tensor] = None


def get_mla_metadata(*args, **kwargs) -> Tuple[FlashMLASchedMeta, None]:
    """Return a fresh decode state and the optional split-count placeholder."""
    return FlashMLASchedMeta(), None


@functools.lru_cache(maxsize=None)
def _device_arch_name(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    return str(getattr(props, "gcnArchName", "") or getattr(props, "gcn_arch_name", ""))


@functools.lru_cache(maxsize=None)
def _device_name(device_index: int) -> str:
    return torch.cuda.get_device_name(device_index)


def _is_gfx_tensor(t: torch.Tensor, arch: str) -> bool:
    if not t.is_cuda:
        return False
    try:
        device_index = t.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        if arch in _device_arch_name(device_index):
            return True
        return arch in _device_name(device_index)
    except Exception:
        return False


if triton is not None:
    @triton.jit(do_not_specialize=[
        "s_kv",
        "in_stride_row",
        "in_stride_head",
        "out_stride_row",
        "out_stride_head",
    ])
    def _sort_sparse_indices_kernel(
        indices,
        out,
        s_kv,
        topk: tl.constexpr,
        block: tl.constexpr,
        in_stride_row,
        in_stride_head,
        out_stride_row,
        out_stride_head,
    ):
        row = tl.program_id(0)
        head = tl.program_id(1)
        offs = tl.arange(0, block)
        mask = offs < topk
        vals = tl.load(indices + row * in_stride_row + head * in_stride_head + offs, mask=mask, other=2147483647)
        valid = (vals >= 0) & (vals < s_kv)
        keys = tl.where(valid, vals, 2147483647)
        keys = tl.sort(keys)
        sorted_vals = tl.where(keys == 2147483647, -1, keys)
        tl.store(out + row * out_stride_row + head * out_stride_head + offs, sorted_vals, mask=mask)


def _safe_sort_sparse_indices(indices: torch.Tensor, s_kv: int) -> torch.Tensor:
    if indices.stride(-1) != 1:
        indices = indices.contiguous()
    if triton is None:
        valid = (indices >= 0) & (indices < s_kv)
        max_value = torch.iinfo(indices.dtype).max
        keys = torch.where(valid, indices, torch.full_like(indices, max_value))
        sorted_indices = torch.sort(keys, dim=-1).values
        return torch.where(sorted_indices == max_value, torch.full_like(sorted_indices, -1), sorted_indices)
    topk = indices.shape[-1]
    block = triton.next_power_of_2(topk)
    out = torch.empty_like(indices)
    rows = indices.shape[0]
    heads = indices.shape[1]
    _sort_sparse_indices_kernel[(rows, heads)](
        indices,
        out,
        s_kv,
        topk,
        block,
        indices.stride(0),
        indices.stride(1),
        out.stride(0),
        out.stride(1),
        num_warps=4,
        num_stages=2,
    )
    return out


def _safe_sort_sparse_indices_inplace(indices: torch.Tensor, s_kv: int) -> torch.Tensor:
    if indices.stride(-1) != 1:
        # The Triton kernel assumes contiguous topk rows. If the input is not
        # row-contiguous, fall back to the out-of-place path rather than writing
        # through a temporary and silently losing the original tensor update.
        return _safe_sort_sparse_indices(indices, s_kv)
    if triton is None:
        valid = (indices >= 0) & (indices < s_kv)
        max_value = torch.iinfo(indices.dtype).max
        keys = torch.where(valid, indices, torch.full_like(indices, max_value))
        sorted_indices = torch.sort(keys, dim=-1).values
        indices.copy_(torch.where(sorted_indices == max_value, torch.full_like(sorted_indices, -1), sorted_indices))
        return indices
    topk = indices.shape[-1]
    block = triton.next_power_of_2(topk)
    rows = indices.shape[0]
    heads = indices.shape[1]
    _sort_sparse_indices_kernel[(rows, heads)](
        indices,
        indices,
        s_kv,
        topk,
        block,
        indices.stride(0),
        indices.stride(1),
        indices.stride(0),
        indices.stride(1),
        num_warps=4,
        num_stages=2,
    )
    return indices


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: FlashMLASchedMeta,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    p_scale: Optional[torch.Tensor] = None,
    # MSA-only. Removed from Stage3; kept so an MSA-era caller gets a clear error.
    kv_block_indexes: Optional[torch.Tensor] = None,
    block_size: int = _MSA_BLOCK_SIZE,
    qo_offset=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run MSA Stage3 decode on token indices returned by Expand.

    Return BF16 output [b, s_q, h_q, 128] and FP32 LSE [b, h_q, s_q].
    block_table and cache_seqlens are accepted for call-site compatibility.
    """
    if kv_block_indexes is not None:
        raise ValueError(
            "flash_mla_with_kvcache: kv_block_indexes is not a Stage3 input. "
            "Call msa128_expand_block_indexes(...) and pass indices=."
        )
    if qo_offset is not None:
        raise ValueError(
            "flash_mla_with_kvcache: qo_offset belongs to msa128_expand_block_indexes, "
            "not Stage3"
        )
    if q.ndim != 4 or q.shape[-1] != 128 or head_dim_v != 128:
        raise ValueError("MSA decode requires q=[b,s_q,h_q,128] and head_dim_v=128")
    if indices is None or causal:
        raise ValueError("MSA decode requires expanded token indices; apply causal masking in Expand")
    if any(x is not None for x in (extra_k_cache, extra_indices_in_kvcache, extra_topk_length)):
        raise ValueError("MSA decode takes one KV cache")
    if not isinstance(tile_scheduler_metadata, FlashMLASchedMeta):
        raise TypeError("tile_scheduler_metadata must come from get_mla_metadata()")
    k_cache = msa128_kv_to_kernel_layout(k_cache, page_size=block_size, decode=True)
    if v_cache is not None:
        v_cache = msa128_kv_to_kernel_layout(v_cache, page_size=block_size, decode=True)
    if not is_fp8_kvcache and k_cache.dtype != torch.bfloat16:
        raise ValueError("BF16 decode requires a bfloat16 K cache")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5

    sched_meta = tile_scheduler_metadata
    config = FlashMLASchedMeta.Config(
        q.shape[0], q.shape[1], q.shape[2], k_cache.shape[1], k_cache.shape[2],
        q.shape[-1], head_dim_v, causal, is_fp8_kvcache, indices.shape[-1],
    )
    if sched_meta.have_initialized and sched_meta.config != config:
        raise ValueError("Incompatible MSA decode inputs for this scheduler metadata")
    splits = num_splits if num_splits is not None else sched_meta.num_splits
    if is_fp8_kvcache and splits is not None and splits.numel() != 1:
        raise ValueError("MSA128 FP8 decode requires a scalar num_splits")
    out, lse, new_meta, new_splits = msa_cuda.sparse_decode_fwd(
        q, k_cache, indices, topk_length, attn_sink, sched_meta.tile_scheduler_metadata,
        splits, None, None, None, head_dim_v, softmax_scale, v_cache,
        q_scale, k_scale, v_scale, p_scale,
    )
    sched_meta.config = config
    sched_meta.have_initialized = True
    sched_meta.tile_scheduler_metadata = new_meta
    sched_meta.num_splits = new_splits
    return out, lse


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 128,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    *,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    p_scale: Optional[torch.Tensor] = None,
    # MSA-only. These belong to msa128_expand_block_indexes, not to Stage3; they
    # are accepted so a framework call written against the MSA API gets a clear
    # error instead of a TypeError.
    kv_block_indexes: Optional[torch.Tensor] = None,
    block_size: int = _MSA_BLOCK_SIZE,
    causal: bool = False,
    qo_offset=None,
    seqused_k=None,
    page_table: Optional[torch.Tensor] = None,
    kv_indices: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Stage3 prefill and return BF16 output, FP32 maximum logits and FP32 LSE."""
    if kv_block_indexes is not None:
        raise ValueError(
            "flash_mla_sparse_fwd: kv_block_indexes is not a Stage3 input. "
            "Call msa128_expand_block_indexes(...) and pass indices=."
        )
    glue = []
    if causal:
        glue.append("causal")
    if qo_offset is not None:
        glue.append("qo_offset")
    if seqused_k is not None:
        glue.append("seqused_k")
    if page_table is not None:
        glue.append("page_table")
    if kv_indices is not None:
        glue.append("kv_indices")
    if cu_seqlens_q is not None:
        glue.append("cu_seqlens_q")
    if cu_seqlens_k is not None:
        glue.append("cu_seqlens_k")
    if glue:
        raise ValueError(
            "flash_mla_sparse_fwd: "
            + ", ".join(glue)
            + " belong to msa128_expand_block_indexes, not Stage3"
        )
    if q.ndim != 3 or q.shape[-1] != 128 or d_v != 128:
        raise ValueError("MSA prefill requires q=[s_q,h_q,128] and d_v=128")
    kv = msa128_kv_to_kernel_layout(kv, page_size=block_size, decode=False)
    if v is not None:
        v = msa128_kv_to_kernel_layout(v, page_size=block_size, decode=False)
    if (topk_length is None and attn_sink is None and kv.shape[0] > indices.shape[-1]
            and any(_is_gfx_tensor(q, arch) for arch in ("gfx936", "gfx92a", "gfx928"))):
        indices = _safe_sort_sparse_indices_inplace(indices, kv.shape[0])
    return msa_cuda.sparse_prefill_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length, v,
        q_scale, k_scale, v_scale, p_scale,
    )
