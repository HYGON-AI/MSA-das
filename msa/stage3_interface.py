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


def _stage3_kv_layout(kv, block_size, decode, paged):
    if paged and kv.ndim == 4:
        # Preserve page strides. Materializing the transposed cache can cost
        # more than attention itself on a long context.
        if kv.shape[1] == 128:
            return kv
        if kv.shape[2] == 128:
            return kv.transpose(1, 2)
        raise ValueError("MSA Top16 attention requires 128-token KV pages")
    return msa128_kv_to_kernel_layout(kv, page_size=block_size, decode=decode)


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
    kv_block_indexes: Optional[torch.Tensor] = None,
    block_size: int = _MSA_BLOCK_SIZE,
    qo_offset=None,
    *,
    k_end: Optional[torch.Tensor] = None,
    kv_page_indptr: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run MSA Stage3 decode on Top16 pages or expanded Top2048 tokens.

    Return BF16 output [b, s_q, h_q, 128] and FP32 LSE [b, h_q, s_q].
    For pages pass exclusive int32 k_end[B*Q] and the request block_table[B,P]
    (or flat block_table plus kv_page_indptr). With no table, IDs are physical.
    Token indices already include the mapping. cache_seqlens is unused.
    """
    if kv_block_indexes is not None:
        raise ValueError(
            "flash_mla_with_kvcache: kv_block_indexes is not a Stage3 input. "
            "Pass indices=pages and k_end=... for direct page attention."
        )
    if qo_offset is not None:
        raise ValueError(
            "flash_mla_with_kvcache: pass k_end for pages or apply qo_offset in Expand"
        )
    if q.ndim != 4 or q.shape[-1] != 128 or head_dim_v != 128:
        raise ValueError("MSA decode requires q=[b,s_q,h_q,128] and head_dim_v=128")
    if indices is None or indices.ndim not in (3, 4) or causal:
        raise ValueError("MSA decode requires indices and causal=False; pass k_end for pages")
    if any(x is not None for x in (extra_k_cache, extra_indices_in_kvcache, extra_topk_length)):
        raise ValueError("MSA decode takes one KV cache")
    if not isinstance(tile_scheduler_metadata, FlashMLASchedMeta):
        raise TypeError("tile_scheduler_metadata must come from get_mla_metadata()")
    page_args = {}
    if indices.shape[-1] == 16:
        if k_end is None or block_size != 128:
            raise ValueError("MSA Top16 decode requires k_end and block_size=128")
        if indices.ndim == 3 and indices.shape[0] == q.shape[0] * q.shape[1]:
            indices = indices.view(*q.shape[:2], *indices.shape[1:])
        page_args = dict(k_end=k_end, page_table=block_table, kv_page_indptr=kv_page_indptr)
    elif k_end is not None or kv_page_indptr is not None:
        raise ValueError("k_end and kv_page_indptr require Top16 page indices")
    k_cache = _stage3_kv_layout(k_cache, block_size, decode=True, paged=bool(page_args))
    if v_cache is not None:
        v_cache = _stage3_kv_layout(v_cache, block_size, decode=True, paged=bool(page_args))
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
    if (page_args and is_fp8_kvcache and splits is not None and splits.is_cuda
            and torch.cuda.is_current_stream_capturing()):
        raise ValueError("Use automatic splits or a CPU split count during graph capture")
    out, lse, new_meta, new_splits = msa_cuda.sparse_decode_fwd(
        q, k_cache, indices, topk_length, attn_sink, sched_meta.tile_scheduler_metadata,
        splits, None, None, None, head_dim_v, softmax_scale, v_cache,
        q_scale, k_scale, v_scale, p_scale, **page_args,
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
    kv_block_indexes: Optional[torch.Tensor] = None,
    block_size: int = _MSA_BLOCK_SIZE,
    causal: bool = False,
    qo_offset=None,
    seqused_k=None,
    page_table: Optional[torch.Tensor] = None,
    kv_indices: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    k_end: Optional[torch.Tensor] = None,
    kv_page_indptr: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BF16 output, FP32 maximum logits and FP32 LSE.

    Top16 pages take exclusive k_end[total_q] and optional page_table[B,P]
    or flat kv_indices with kv_page_indptr. Pass cu_seqlens_q for packed Q.
    Top2048 token indices already include masking and remapping.
    """
    if kv_block_indexes is not None:
        raise ValueError(
            "flash_mla_sparse_fwd: kv_block_indexes is not a Stage3 input. "
            "Pass indices=pages and k_end=... for direct page attention."
        )
    if indices is None or indices.ndim != 3:
        raise ValueError("MSA prefill requires indices=[total_q,h_kv,16 or 2048]")
    page_args = {}
    if indices.shape[-1] == 16:
        if k_end is None or block_size != 128:
            raise ValueError("MSA Top16 prefill requires k_end and block_size=128")
        if kv_indices is not None and page_table is not None:
            raise ValueError("Provide only one of page_table and kv_indices")
        page_args = dict(k_end=k_end, cu_seqlens_q=cu_seqlens_q,
                         page_table=kv_indices if kv_indices is not None else page_table,
                         kv_page_indptr=kv_page_indptr)
    elif k_end is not None or kv_page_indptr is not None:
        raise ValueError("k_end and kv_page_indptr require Top16 page indices")
    glue = []
    if causal:
        glue.append("causal")
    if qo_offset is not None:
        glue.append("qo_offset")
    if seqused_k is not None:
        glue.append("seqused_k")
    if not page_args and page_table is not None:
        glue.append("page_table")
    if not page_args and kv_indices is not None:
        glue.append("kv_indices")
    if not page_args and cu_seqlens_q is not None:
        glue.append("cu_seqlens_q")
    if cu_seqlens_k is not None:
        glue.append("cu_seqlens_k")
    if glue:
        raise ValueError(
            "flash_mla_sparse_fwd: "
            + ", ".join(glue)
            + " require explicit Expand. For pages pass the visible prefix as k_end."
        )
    if q.ndim != 3 or q.shape[-1] != 128 or d_v != 128:
        raise ValueError("MSA prefill requires q=[s_q,h_q,128] and d_v=128")
    kv = _stage3_kv_layout(kv, block_size, decode=False, paged=bool(page_args))
    if v is not None:
        v = _stage3_kv_layout(v, block_size, decode=False, paged=bool(page_args))
    if (not page_args and topk_length is None and attn_sink is None and kv.shape[0] > indices.shape[-1]
            and any(_is_gfx_tensor(q, arch) for arch in ("gfx936", "gfx92a", "gfx928"))):
        indices = _safe_sort_sparse_indices_inplace(indices, kv.shape[0])
    return msa_cuda.sparse_prefill_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length, v,
        q_scale, k_scale, v_scale, p_scale, **page_args,
    )
