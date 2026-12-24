"""MSA (MiniMax Sparse Attention) 128/128 Python surface.

Stage1 scores KV pages and Stage2 selects 16 logical page IDs per query head.
Fixed-length batches can run both with msa128_select_pages. Stage3 accepts the
IDs with k_end and a page map, or token indices from msa128_expand_block_indexes.
"""

from typing import Optional, Tuple

import torch

import msa.cuda as msa_cuda


_MSA_TOKEN_TOPK = 2048
_MSA_BLOCK_SIZE = 128
_MSA_NUM_BLOCKS = _MSA_TOKEN_TOPK // _MSA_BLOCK_SIZE


def expand_kv_block_indexes_to_token_indices(
    kv_block_indexes: torch.Tensor,
    *,
    block_size: int = _MSA_BLOCK_SIZE,
    token_topk: int = _MSA_TOKEN_TOPK,
) -> torch.Tensor:
    """Expand MiniMax MSA block-ids into token-level sparse indices.

    Args:
        kv_block_indexes: int32, last dim is the number of KV blocks (normally 16).
            Invalid slots are ``-1`` (MSA indexer padding). Other dims are passed
            through, e.g. prefill ``[s_q, h_kv, 16]`` or decode
            ``[batch, s_q, h_kv, 16]`` / ``[batch, s_q, 16]``.
        block_size: tokens per block. MSA uses 128.
        token_topk: kernel token topk. MSA 128 fast path is 2048. If
            ``num_blocks * block_size < token_topk``, the tail is padded with ``-1``.

    Returns:
        int32 token indices with last dim ``token_topk``. Valid block ``b`` becomes
        ``[b * block_size, ..., (b + 1) * block_size - 1]``. ``-1`` blocks become
        ``block_size`` copies of ``-1``. Kernel formula is unchanged; this is
        interface-only.
    """
    if kv_block_indexes.dtype != torch.int32:
        raise TypeError(
            f"kv_block_indexes must be torch.int32, got {kv_block_indexes.dtype}"
        )
    if kv_block_indexes.ndim < 1:
        raise ValueError("kv_block_indexes must have at least one dimension")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if token_topk <= 0:
        raise ValueError(f"token_topk must be positive, got {token_topk}")
    if token_topk % block_size != 0:
        raise ValueError(
            f"token_topk={token_topk} must be divisible by block_size={block_size}"
        )

    num_blocks = kv_block_indexes.shape[-1]
    max_blocks = token_topk // block_size
    if num_blocks > max_blocks:
        raise ValueError(
            f"kv_block_indexes last dim {num_blocks} expands past token_topk="
            f"{token_topk} with block_size={block_size}"
        )

    blocks = kv_block_indexes.unsqueeze(-1)
    offsets = torch.arange(
        block_size, device=kv_block_indexes.device, dtype=torch.int32
    )
    tokens = blocks * block_size + offsets
    tokens = torch.where(blocks >= 0, tokens, torch.full_like(tokens, -1))
    tokens = tokens.reshape(*kv_block_indexes.shape[:-1], num_blocks * block_size)
    if tokens.shape[-1] < token_topk:
        pad = token_topk - tokens.shape[-1]
        tokens = torch.cat(
            [
                tokens,
                tokens.new_full((*tokens.shape[:-1], pad), -1),
            ],
            dim=-1,
        )
    return tokens.contiguous()


def msa128_stage1_page_max(
    q: torch.Tensor,
    k: torch.Tensor,
    qo_segment_lens: Optional[torch.Tensor] = None,
    kv_segment_lens: Optional[torch.Tensor] = None,
    *,
    causal: bool = True,
    qo_offset: Optional[object] = None,
    kv_indices: Optional[torch.Tensor] = None,
    k_end: Optional[torch.Tensor] = None,
    max_kv_len: Optional[int] = None,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    is_prefill: bool = True,
    is_decode: bool = False,
    is_verify: bool = False,
) -> torch.Tensor:
    """MSA Stage1 Dense OnlyScore (gfx938).

    Same formula and layouts as ``fmha_sm100(..., output_o=False, output_maxscore=True)``:

    ``max_score[h, page, q] = max_{t in page, visible} (q[h] · k[t])``.

    Args:
        q: ``[total_q, Hq, 128]`` bfloat16, or float8_e4m3fn (FP8 mode S2, gfx938 only).
        k: packed ``[total_k, Hkv, 128]`` or paged ``[pages, Hkv, 128, 128]``, same dtype as q.
        q_scale / k_scale: FP8 only. fp32 device tensors with one element, > 0. The fp32
            accumulator of ``Q8 . K8`` is multiplied by ``q_scale * k_scale`` (applied after the
            page max). FP8 needs ``Hkv == 1`` or ``Hq / Hkv % 16 == 0``. Kernel pick:
            ``MSA_STAGE1_FP8_KERNEL=v8`` (default: single LDS stage, branch-free hot loop, batched
            DS_READ, and a per-launch choice of how many pages each CTA walks; pin it with
            ``MSA_STAGE1_FP8_PAGES=4|8|16|32``), ``v7``, ``v6``, ``v4``,
            ``v1`` (single stage) or ``v2`` (double stage; lower
            occupancy, no faster). Decode/verify kernel pick: ``MSA_STAGE1_DECODE_FP8_KERNEL=v1``
            (only version).
        is_prefill / is_decode / is_verify: phase flags from the framework; exactly one must be
            true (default ``is_prefill``). Selects the kernel family per arch/dtype (bf16 gfx938:
            prefill -> v10, decode and verify -> v8; fp8 prefill -> v8; fp8 gfx938: decode and verify ->
            v1).
        qo_segment_lens / kv_segment_lens: packed varlen, ``[batch]`` int32.
            If omitted, a single request is inferred from ``q``/``k`` (contiguous only).
        causal: default True (MSA). Visible tokens are ``k_pos <= q_pos + qo_offset``.
        qo_offset: int, or ``[batch]`` int32. Default ``kv_len - q_len`` per request.
        kv_indices: packed page table when ``k`` is 4D. Length
            ``sum(ceil(kv_len / 128))``.
        k_end: optional ``[total_q]`` exclusive visible-K end; overrides causal.
        max_kv_len: optional per-request KV token capacity. Required when capturing
            GPU segment lengths; fixes the output shape and launch capacity while
            allowing GPU lengths to change in place between graph replays.
            Q/K buffers and the packed page table must cover the active lengths.
            CPU metadata is captured as constants, not reread on replay.

    Returns:
        ``max_score``: ``[Hq, max_k_tiles, total_q]`` float32.
        ``max_k_tiles = ceil(ceil(max_kv_len/128)/128)*128`` (Stage2 align; extra pages ``-inf``).
    """
    qo_scalar = -1
    qo_tensor = None
    if isinstance(qo_offset, torch.Tensor):
        qo_tensor = qo_offset
    elif qo_offset is not None:
        qo_scalar = int(qo_offset)
    return msa_cuda.msa128_stage1_page_max(
        q,
        k,
        k_end,
        causal,
        qo_scalar,
        qo_segment_lens,
        kv_segment_lens,
        qo_tensor,
        kv_indices,
        -1 if max_kv_len is None else int(max_kv_len),
        q_scale,
        k_scale,
        is_prefill,
        is_decode,
        is_verify,
    )


def msa128_select_pages(
    q: torch.Tensor,
    k: torch.Tensor,
    page_table: torch.Tensor,
    k_end: torch.Tensor,
    *,
    num_valid_pages: Optional[int] = None,
    force_begin_blocks: int = 0,
    force_end_blocks: int = 0,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select Top16 pages on gfx938 for a fixed number of queries per request.

    Index Q is [B, Q, 4, 128] and index K is [physical_pages, 1, 128, 128].
    Both are contiguous BF16 or FP8 E4M3FN. FP8 needs FP32 device scales.
    Q=1 uses Decode, Q=8 uses Verify8, other lengths use Prefill.

    page_table[B, capacity] maps logical pages to physical pages. k_end[B*Q]
    holds the exclusive visible token count in each request. Both tensors are
    int32 on the same GPU and may be updated in place between graph replays.
    The table width sets the score capacity, rounded up to 128 pages for ties.
    num_valid_pages defaults to the table width and sets the forced suffix
    and final ID cutoff, as in msa128_stage2_topk_select. The suffix is shared
    by the batch. Pass the same k_end to Stage3 to mask selected padding pages.

    Returns int32 [B*Q, 4, 16] logical page IDs in ascending order with -1
    padding. Use the separate stage APIs for variable query counts or scores.
    """
    return msa_cuda.msa128_select_pages(
        q, k, page_table, k_end,
        num_valid_pages=-1 if num_valid_pages is None else int(num_valid_pages),
        force_begin_blocks=force_begin_blocks, force_end_blocks=force_end_blocks,
        q_scale=q_scale, k_scale=k_scale,
    )


def msa128_stage2_topk_select(
    max_score: torch.Tensor,
    topk: int = 16,
    num_valid_pages: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
    force_begin_blocks: int = 0,
    force_end_blocks: int = 0,
    *,
    k_end: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MSA Stage2 page topk (gfx938). Same contract as ``fmha_sm100.sparse_topk_select``.

    Args:
        max_score: ``[Hq, max_k_tiles, total_q]`` float32, contiguous.
            Padding tiles beyond the live KV page count should be ``-inf``.
        topk: must be 16.
        num_valid_pages: ``ceil(kv_len / 128)``. Indices ``>= num_valid_pages``
            become ``-1`` and are sorted to the tail. Default: ``max_k_tiles``.
        force_begin_blocks: always include pages ``[0, N)``.
        force_end_blocks: always include the last N live pages.
        output: optional preallocated ``[total_q, Hq, 16]`` int32.
        k_end: optional contiguous device int32 ``[total_q]`` exclusive token
            bounds. Scores beyond each bound must be ``-inf``. The kernel can
            skip masked pages unless a suffix is forced. Ties at the selection
            boundary preserve the original full-width page choices.

    Returns:
        ``kv_block_indexes``: ``[total_q, Hq, 16]`` int32, ascending page ids,
        ``-1`` padded at the tail.
    """
    if max_score.dtype != torch.float32:
        raise TypeError(f"max_score must be float32, got {max_score.dtype}")
    if max_score.dim() != 3:
        raise ValueError(f"max_score must be 3D, got {tuple(max_score.shape)}")
    if not max_score.is_contiguous():
        raise ValueError("max_score must be contiguous")
    if topk != 16:
        raise ValueError(f"topk must be 16, got {topk}")
    nvp = int(num_valid_pages) if num_valid_pages is not None else -1
    args = (
        max_score,
        int(topk),
        nvp,
        int(force_begin_blocks),
        int(force_end_blocks),
        output,
    )
    if k_end is None:
        return msa_cuda.msa128_stage2_topk_select(*args)
    if not getattr(msa_cuda, "MSA128_STAGE2_LIVE_BOUNDS", False):
        raise RuntimeError("Rebuild FlashMLA to use Stage2 k_end bounds")
    return msa_cuda.msa128_stage2_topk_select(*args, k_end)


def _maybe_int32_tensor(x, like: torch.Tensor):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        t = x
        if t.dtype != torch.int32:
            t = t.to(dtype=torch.int32)
        return t.to(device=like.device)
    return torch.tensor(int(x), device=like.device, dtype=torch.int32)


def msa128_expand_block_indexes(
    kv_block_indexes: torch.Tensor,
    *,
    causal: bool = True,
    qo_offset=None,
    seqused_k=None,
    page_table: Optional[torch.Tensor] = None,
    kv_indices: Optional[torch.Tensor] = None,
    kv_page_indptr: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    s_q_axis: int = 0,
) -> torch.Tensor:
    """MSA page indexes → DSA token indexes (gfx938 GPU kernel).

    Use this for consumers that require token indices. For direct Stage3
    attention pass the original page IDs, k_end and page table instead.
    """
    if kv_block_indexes.dtype != torch.int32:
        raise TypeError(
            f"kv_block_indexes must be int32, got {kv_block_indexes.dtype}"
        )
    if kv_block_indexes.dim() < 2:
        raise ValueError("kv_block_indexes must have last dim = number of pages")
    return msa_cuda.msa128_expand_block_indexes(
        kv_block_indexes,
        bool(causal),
        _maybe_int32_tensor(qo_offset, kv_block_indexes),
        _maybe_int32_tensor(seqused_k, kv_block_indexes),
        page_table,
        kv_indices,
        kv_page_indptr,
        cu_seqlens_q,
        cu_seqlens_k,
        output,
        int(s_q_axis),
    )


def _as_int32(x, like: torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=like.device, dtype=torch.int32)
    return torch.tensor(int(x), device=like.device, dtype=torch.int32)


def _broadcast_leading(x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    while x.ndim < tokens.ndim:
        x = x.unsqueeze(-1)
    return x


def _view_along_axis(vec: torch.Tensor, tokens: torch.Tensor, axis: int) -> torch.Tensor:
    view = [1] * tokens.ndim
    view[axis] = -1
    return vec.reshape(*view)


def _validate_cu_seqlens(cu_seqlens, *, name: str, like: torch.Tensor) -> torch.Tensor:
    cu = _as_int32(cu_seqlens, like).reshape(-1).contiguous()
    if cu.numel() < 2:
        raise ValueError(f"{name} must have shape [batch+1], got {tuple(cu.shape)}")
    if int(cu[0].item()) != 0:
        raise ValueError(f"{name}[0] must be 0, got {int(cu[0].item())}")
    if bool((cu[1:] < cu[:-1]).any().item()):
        raise ValueError(f"{name} must be nondecreasing")
    return cu


def packed_q_batch_ids_and_pos(
    cu_seqlens_q: torch.Tensor,
    total_q: int,
    *,
    like: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map packed Q index ``0..total_q-1`` to ``(batch_id, q_pos_local)``."""
    cu = _validate_cu_seqlens(cu_seqlens_q, name="cu_seqlens_q", like=like)
    if int(cu[-1].item()) != total_q:
        raise ValueError(
            f"cu_seqlens_q[-1]={int(cu[-1].item())} != packed Q length {total_q}"
        )
    q_index = torch.arange(total_q, device=like.device, dtype=torch.int32)
    batch_id = torch.searchsorted(cu[1:], q_index, right=True).to(torch.int64)
    q_pos = q_index - cu[batch_id]
    return batch_id, q_pos


def _normalize_per_q_attr(x, *, batch_ids, total_q, batch, like, name: str) -> torch.Tensor:
    t = _as_int32(x, like).reshape(-1)
    if t.numel() == 1:
        return t.expand(total_q).contiguous()
    if t.numel() == batch:
        return t[batch_ids]
    if t.numel() == total_q:
        return t
    raise ValueError(
        f"{name} must be scalar, [batch={batch}], or [total_q={total_q}], got {tuple(t.shape)}"
    )


def build_msa128_page_table_from_kv_indices(
    kv_indices: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    page_size: int = _MSA_BLOCK_SIZE,
) -> torch.Tensor:
    """Flat per-request physical pages → ``page_table [batch, max_pages]``.

    Same layout MiniMax ``sparse_fmha`` builds from ``kv_indices`` + KV lengths.
    Unused slots are ``-1``.
    """
    if kv_indices.dtype != torch.int32:
        raise TypeError(f"kv_indices must be torch.int32, got {kv_indices.dtype}")
    pages = kv_indices.reshape(-1).contiguous()
    cu = _validate_cu_seqlens(cu_seqlens_k, name="cu_seqlens_k", like=pages)
    kv_lens = (cu[1:] - cu[:-1]).tolist()
    pages_per = [(int(kl) + page_size - 1) // page_size for kl in kv_lens]
    batch = len(pages_per)
    max_pages = max(pages_per) if pages_per else 0
    expected = sum(pages_per)
    if pages.numel() != expected:
        raise ValueError(
            f"kv_indices length {pages.numel()} != sum of pages per request {expected} "
            f"(cu_seqlens_k={cu.tolist()}, page_size={page_size})"
        )
    table = torch.full(
        (batch, max_pages), -1, dtype=torch.int32, device=pages.device
    )
    offset = 0
    for b, n in enumerate(pages_per):
        if n:
            table[b, :n] = pages[offset : offset + n]
        offset += n
    return table


def apply_msa_sparse_token_masks(
    tokens: torch.Tensor,
    *,
    seqused_k=None,
    causal: bool = False,
    qo_offset=None,
    s_q_axis: int = 0,
    q_pos=None,
) -> torch.Tensor:
    """Mask logical token indices. Kernel still only sees ``-1`` / OOB.

    Causal is bottom-right: keep ``token <= q_pos + qo_offset`` along ``s_q_axis``.
    Packed varlen passes **per-request** ``q_pos`` (not ``arange(total_q)``).
    ``seqused_k`` drops tokens at or past the live KV length (partial last page).
    """
    if tokens.dtype != torch.int32:
        raise TypeError(f"tokens must be torch.int32, got {tokens.dtype}")
    valid = tokens >= 0
    if seqused_k is not None:
        sk = _broadcast_leading(_as_int32(seqused_k, tokens), tokens)
        valid = valid & (tokens < sk)
    if causal:
        s_q = tokens.shape[s_q_axis]
        if q_pos is None:
            q_pos_vec = torch.arange(s_q, device=tokens.device, dtype=torch.int32)
        else:
            q_pos_vec = _as_int32(q_pos, tokens).reshape(-1)
            if q_pos_vec.numel() != s_q:
                raise ValueError(
                    f"q_pos length {q_pos_vec.numel()} != tokens.shape[{s_q_axis}]={s_q}"
                )
        q_limit = _view_along_axis(q_pos_vec, tokens, s_q_axis)
        if qo_offset is not None:
            q_limit = q_limit + _broadcast_leading(_as_int32(qo_offset, tokens), tokens)
        valid = valid & (tokens <= q_limit)
    return torch.where(valid, tokens, tokens.new_full((), -1))


def remap_logical_tokens_through_page_table(
    tokens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int = _MSA_BLOCK_SIZE,
    *,
    batch_ids=None,
    s_q_axis: int = 0,
) -> torch.Tensor:
    """Map logical token ids through a (possibly shuffled) page table.

    ``page_table`` is ``[max_pages]`` or ``[batch, max_pages]``. Logical token
    ``t`` becomes ``page_table[t // page_size] * page_size + t % page_size``.
    Packed varlen uses ``batch_ids`` along ``s_q_axis`` to pick the request row.
    ``-1`` stays ``-1``. Kernel addressing is unchanged: physical
    ``page * page_size + offset``.
    """
    if page_table.dtype != torch.int32:
        raise TypeError(f"page_table must be torch.int32, got {page_table.dtype}")
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    page_table = page_table.to(device=tokens.device)
    invalid = tokens < 0
    logical_page = (tokens.clamp(min=0) // page_size).to(torch.int64)
    offset = tokens.clamp(min=0) % page_size
    max_pages = page_table.shape[-1]
    logical_page = logical_page.clamp(max=max(max_pages - 1, 0))
    if page_table.ndim == 1:
        phys_page = page_table[logical_page]
    elif page_table.ndim == 2:
        if batch_ids is not None:
            b_vec = batch_ids.to(device=tokens.device, dtype=torch.int64).reshape(-1)
            if b_vec.numel() != tokens.shape[s_q_axis]:
                raise ValueError(
                    f"batch_ids length {b_vec.numel()} != tokens.shape[{s_q_axis}]="
                    f"{tokens.shape[s_q_axis]}"
                )
            b_idx = _view_along_axis(b_vec, tokens, s_q_axis).expand_as(logical_page)
            phys_page = page_table[b_idx, logical_page]
        else:
            if tokens.shape[0] != page_table.shape[0]:
                raise ValueError(
                    f"page_table batch {page_table.shape[0]} != tokens batch {tokens.shape[0]}. "
                    "Packed Q (total_q != batch) needs cu_seqlens_q so each token can "
                    "index page_table[request]"
                )
            b = tokens.shape[0]
            b_idx = torch.arange(b, device=tokens.device).view(
                b, *([1] * (tokens.ndim - 1))
            ).expand_as(logical_page)
            phys_page = page_table[b_idx, logical_page]
    else:
        raise ValueError(
            f"page_table must be 1D or 2D, got shape {tuple(page_table.shape)}"
        )
    phys = phys_page * page_size + offset
    return torch.where(invalid, tokens.new_full((), -1), phys.to(tokens.dtype))


def msa128_kv_to_kernel_layout(
    kv: torch.Tensor,
    *,
    page_size: int = _MSA_BLOCK_SIZE,
    decode: bool = False,
) -> torch.Tensor:
    """Normalize MSA / flashmla paged KV to what the kernel already eats.

    - 3D ``[s_kv, h_kv, d]``: prefill native; decode views as
      ``[pages, page_size, h_kv, d]`` when ``s_kv`` is a multiple of page_size.
    - 4D ``[pages, page_size, h_kv, d]``: flashmla decode native.
    - 4D ``[pages, h_kv, page_size, d]``: MiniMax MSA native, permute dim 1/2.
    Prefill returns 3D ``[pages * page_size, h_kv, d]``.
    """
    if kv.ndim == 3:
        if not decode:
            return kv
        s_kv, h_kv, d = kv.shape
        if s_kv % page_size != 0:
            raise ValueError(
                f"decode 3D kv length {s_kv} is not a multiple of page_size={page_size}"
            )
        return kv.view(s_kv // page_size, page_size, h_kv, d)
    if kv.ndim != 4:
        raise ValueError(f"kv must be 3D or 4D, got {kv.ndim}D {tuple(kv.shape)}")
    pages, a, b, d = kv.shape
    # Native flashmla: [pages, page_len, h_kv, d]. MiniMax: [pages, h_kv, page_len, d].
    # Decode UT page_len is often 64; MSA product page_len is 128. Do not require
    # the caller to pass block_size when dim1 is already a page length.
    native_page = a in (64, 128)
    minimax_page = b in (64, 128)
    if a == page_size or (native_page and not minimax_page):
        laid = kv
    elif b == page_size or (minimax_page and not native_page):
        laid = kv.permute(0, 2, 1, 3).contiguous()
    else:
        raise ValueError(
            f"cannot infer paged KV layout from {tuple(kv.shape)} "
            f"with page_size={page_size}"
        )
    if decode:
        return laid
    return laid.reshape(pages * laid.size(1), laid.size(2), d)


def prepare_msa128_sparse_token_indices(
    indices: Optional[torch.Tensor] = None,
    kv_block_indexes: Optional[torch.Tensor] = None,
    *,
    block_size: int = _MSA_BLOCK_SIZE,
    token_topk: int = _MSA_TOKEN_TOPK,
    seqused_k=None,
    causal: bool = False,
    qo_offset=None,
    page_table: Optional[torch.Tensor] = None,
    kv_indices: Optional[torch.Tensor] = None,
    s_q_axis: int = 0,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
) -> torch.Tensor:
    """Expand / mask / remap MSA sparse indices. Kernel formula is unchanged.

    Order: block→token (logical) → causal + seqused_k → page_table remap.
    Packed varlen: ``cu_seqlens_q`` makes causal ``q_pos`` per-request;
    ``cu_seqlens_k`` supplies per-request KV length / builds ``page_table``
    from flat ``kv_indices``. ``kv_indices`` is a 1D physical page list
    (MSA adapter) when ``page_table`` is omitted.
    """
    tokens = _resolve_sparse_token_indices(
        indices, kv_block_indexes, block_size=block_size, what="prepare_msa128_sparse_token_indices"
    )
    total_q = tokens.shape[s_q_axis]
    batch_ids = None
    q_pos = None
    q_lens = None
    batch = None

    if cu_seqlens_q is not None:
        batch_ids, q_pos = packed_q_batch_ids_and_pos(
            cu_seqlens_q, total_q, like=tokens
        )
        cu_q = _validate_cu_seqlens(cu_seqlens_q, name="cu_seqlens_q", like=tokens)
        q_lens = cu_q[1:] - cu_q[:-1]
        batch = int(q_lens.numel())

    kv_lens = None
    if cu_seqlens_k is not None:
        cu_k = _validate_cu_seqlens(cu_seqlens_k, name="cu_seqlens_k", like=tokens)
        kv_lens = cu_k[1:] - cu_k[:-1]
        if batch is None:
            batch = int(kv_lens.numel())
        elif int(kv_lens.numel()) != batch:
            raise ValueError(
                f"cu_seqlens_q batch {batch} != cu_seqlens_k batch {int(kv_lens.numel())}"
            )
        if seqused_k is None:
            seqused_k = kv_lens
        if batch_ids is None and tokens.shape[s_q_axis] != batch:
            raise ValueError(
                "cu_seqlens_k with packed Q (total_q != batch) needs cu_seqlens_q "
                "so each token can pick that request's seqused_k / page_table row"
            )

    seqused_for_mask = seqused_k
    qo_for_mask = qo_offset
    if batch_ids is not None:
        if seqused_k is not None:
            seqused_for_mask = _normalize_per_q_attr(
                seqused_k,
                batch_ids=batch_ids,
                total_q=total_q,
                batch=batch,
                like=tokens,
                name="seqused_k",
            )
            seqused_for_mask = _view_along_axis(seqused_for_mask, tokens, s_q_axis)
        if causal and qo_offset is None and seqused_for_mask is not None:
            q_lens_tok = _view_along_axis(q_lens[batch_ids], tokens, s_q_axis)
            qo_for_mask = seqused_for_mask - q_lens_tok
        elif qo_offset is not None:
            qo_tok = _normalize_per_q_attr(
                qo_offset,
                batch_ids=batch_ids,
                total_q=total_q,
                batch=batch,
                like=tokens,
                name="qo_offset",
            )
            qo_for_mask = _view_along_axis(qo_tok, tokens, s_q_axis)
    elif causal and qo_offset is None and seqused_k is not None and s_q_axis < tokens.ndim:
        s_q = tokens.shape[s_q_axis]
        sk = _as_int32(seqused_k, tokens)
        qo_for_mask = sk - s_q

    if seqused_for_mask is not None or causal:
        tokens = apply_msa_sparse_token_masks(
            tokens,
            seqused_k=seqused_for_mask,
            causal=causal,
            qo_offset=qo_for_mask,
            s_q_axis=s_q_axis,
            q_pos=q_pos,
        )

    table = page_table
    if table is None and kv_indices is not None:
        if cu_seqlens_k is not None and kv_indices.ndim == 1:
            table = build_msa128_page_table_from_kv_indices(
                kv_indices, cu_seqlens_k, page_size=block_size
            )
        else:
            table = kv_indices
    if table is not None:
        tokens = remap_logical_tokens_through_page_table(
            tokens,
            table,
            page_size=block_size,
            batch_ids=batch_ids,
            s_q_axis=s_q_axis,
        )
    return tokens.contiguous()


def _resolve_sparse_token_indices(
    indices: Optional[torch.Tensor],
    kv_block_indexes: Optional[torch.Tensor],
    *,
    block_size: int,
    what: str,
) -> torch.Tensor:
    if kv_block_indexes is not None and indices is not None:
        raise ValueError(
            f"{what}: pass exactly one of indices (token-level) or kv_block_indexes"
        )
    if kv_block_indexes is not None:
        return expand_kv_block_indexes_to_token_indices(
            kv_block_indexes, block_size=block_size, token_topk=_MSA_TOKEN_TOPK
        )
    if indices is None:
        raise ValueError(f"{what}: indices or kv_block_indexes is required")
    return indices

