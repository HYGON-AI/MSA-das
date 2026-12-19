"""MSA expand kernel: 16 logical pages → 2048 DSA token indexes.

Golden is ``prepare_msa128_sparse_token_indices`` (bit-exact). Does not run Stage3.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]

import sys

import torch

from msa import (
    msa128_expand_block_indexes,
    prepare_msa128_sparse_token_indices,
    build_msa128_page_table_from_kv_indices,
)


BLOCK = 128
NUM_BLOCKS = 16
TOKEN_TOPK = 2048
H_KV = 4


def _cu(lens, device):
    t = torch.zeros(len(lens) + 1, dtype=torch.int32, device=device)
    t[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int32, device=device), dim=0)
    return t


def _blocks(s_q, h_kv, valid_blocks, device, offset=0):
    idx = torch.full((s_q, h_kv, NUM_BLOCKS), -1, dtype=torch.int32, device=device)
    chosen = torch.arange(offset, offset + valid_blocks, device=device, dtype=torch.int32)
    idx[:, :, :valid_blocks] = chosen.view(1, 1, valid_blocks).expand(s_q, h_kv, valid_blocks)
    return idx


def _assert_equal(got, gold, name):
    if tuple(got.shape) != tuple(gold.shape):
        raise AssertionError(
            f"{name}: shape {tuple(got.shape)} != golden {tuple(gold.shape)}"
        )
    if got.dtype != gold.dtype:
        raise AssertionError(f"{name}: dtype {got.dtype} != {gold.dtype}")
    if torch.equal(got, gold):
        print(f"[PASS] {name}")
        return
    diff = got != gold
    n = int(diff.sum().item())
    first = diff.nonzero()[0].tolist()
    raise AssertionError(
        f"{name}: {n} mismatches, first {first} got={got[tuple(first)].item()} "
        f"gold={gold[tuple(first)].item()}"
    )


def _vs_prepare(blocks, name, **kwargs):
    gold = prepare_msa128_sparse_token_indices(kv_block_indexes=blocks, **kwargs)
    got = msa128_expand_block_indexes(blocks, **kwargs)
    _assert_equal(got, gold, name)
    return got


def test_expand_pages():
    device = torch.device("cuda")
    blocks = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            [3, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    got = _vs_prepare(blocks, "expand 16 pages + -1 holes", causal=False, s_q_axis=0)
    assert got.shape == (2, TOKEN_TOPK)
    assert torch.equal(got[0, :BLOCK], torch.arange(BLOCK, dtype=torch.int32, device=device))
    assert torch.equal(
        got[0, 15 * BLOCK : 16 * BLOCK],
        torch.arange(15 * BLOCK, 16 * BLOCK, dtype=torch.int32, device=device),
    )
    assert torch.equal(got[1, :BLOCK], torch.arange(3 * BLOCK, 4 * BLOCK, dtype=torch.int32, device=device))
    assert torch.all(got[1, BLOCK : 2 * BLOCK] == -1)
    assert torch.equal(
        got[1, 2 * BLOCK : 3 * BLOCK],
        torch.arange(7 * BLOCK, 8 * BLOCK, dtype=torch.int32, device=device),
    )
    assert torch.all(got[1, 3 * BLOCK :] == -1)

    short = torch.tensor([[0, 2]], dtype=torch.int32, device=device)
    padded = _vs_prepare(short, "expand last dim < 16 pad to 2048", causal=False, s_q_axis=0)
    assert padded.shape[-1] == TOKEN_TOPK
    assert torch.all(padded[0, 2 * BLOCK :] == -1)


def test_seqused_and_causal():
    device = torch.device("cuda")
    blocks = torch.tensor([[[0, 1] + [-1] * 14]], dtype=torch.int32, device=device)
    masked = _vs_prepare(
        blocks, "seqused_k trims last page", seqused_k=BLOCK + 17, causal=False, s_q_axis=0
    )
    assert torch.equal(
        masked[0, 0, BLOCK : BLOCK + 17],
        torch.arange(BLOCK, BLOCK + 17, dtype=torch.int32, device=device),
    )
    assert torch.all(masked[0, 0, BLOCK + 17 :] == -1)

    causal_blocks = torch.tensor(
        [[[0] + [-1] * 15], [[0] + [-1] * 15]],
        dtype=torch.int32,
        device=device,
    )
    causal = _vs_prepare(
        causal_blocks, "causal q_pos + qo_offset", causal=True, qo_offset=0, s_q_axis=0
    )
    assert torch.equal(causal[0, 0, :1], torch.tensor([0], dtype=torch.int32, device=device))
    assert torch.all(causal[0, 0, 1:BLOCK] == -1)
    assert torch.equal(causal[1, 0, :2], torch.arange(2, dtype=torch.int32, device=device))
    assert torch.all(causal[1, 0, 2:BLOCK] == -1)


def test_page_table_physical():
    device = torch.device("cuda")
    perm = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
    remapped = _vs_prepare(
        torch.tensor([[0, 1] + [-1] * 14], dtype=torch.int32, device=device),
        "page_table physical_page*128+offset",
        causal=False,
        page_table=perm,
        s_q_axis=0,
    )
    assert torch.equal(
        remapped[0, :BLOCK],
        torch.arange(2 * BLOCK, 3 * BLOCK, dtype=torch.int32, device=device),
    )
    assert torch.equal(
        remapped[0, BLOCK : 2 * BLOCK],
        torch.arange(BLOCK, dtype=torch.int32, device=device),
    )


def test_packed_q_pos():
    device = torch.device("cuda")
    cu_q = _cu([2, 3], device)
    blocks = _blocks(5, 1, 1, device)
    causal = _vs_prepare(
        blocks,
        "packed cu_seqlens_q uses per-request q_pos",
        causal=True,
        qo_offset=0,
        cu_seqlens_q=cu_q,
        s_q_axis=0,
    )
    # Packed token 2 is request 1 position 0 → only logical token 0, not 0..2.
    assert torch.equal(causal[0, 0, :1], torch.tensor([0], dtype=torch.int32, device=device))
    assert torch.all(causal[0, 0, 1:BLOCK] == -1)
    assert torch.equal(causal[2, 0, :1], torch.tensor([0], dtype=torch.int32, device=device))
    assert torch.all(causal[2, 0, 1:BLOCK] == -1)
    assert torch.equal(causal[4, 0, :3], torch.arange(3, dtype=torch.int32, device=device))
    assert torch.all(causal[4, 0, 3:BLOCK] == -1)

    wrong = _vs_prepare(
        blocks,
        "no cu_seqlens_q uses global q_pos (same wrong as prepare)",
        causal=True,
        qo_offset=0,
        s_q_axis=0,
    )
    assert torch.equal(
        wrong[2, 0, :3], torch.arange(3, dtype=torch.int32, device=device)
    )

    _vs_prepare(
        _blocks(5, 1, 2, device),
        "packed cu_seqlens_k as seqused_k",
        causal=False,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=_cu([BLOCK + 17, 2 * BLOCK], device),
        s_q_axis=0,
    )

    kv_indices = torch.tensor([2, 0, 1, 5, 3], dtype=torch.int32, device=device)
    cu_k = _cu([2 * BLOCK, 3 * BLOCK], device)
    table = build_msa128_page_table_from_kv_indices(kv_indices, cu_k)
    _vs_prepare(
        _blocks(5, 1, 1, device),
        "packed page_table per request",
        causal=False,
        cu_seqlens_q=cu_q,
        page_table=table[:, :1].contiguous(),
        s_q_axis=0,
    )
    _vs_prepare(
        _blocks(5, 1, 1, device),
        "packed kv_indices + cu_seqlens_k",
        causal=False,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        kv_indices=kv_indices,
        s_q_axis=0,
    )


def test_decode_layout():
    device = torch.device("cuda")
    b, s_q, h = 2, 2, H_KV
    pages = torch.full((b, s_q, h, NUM_BLOCKS), -1, dtype=torch.int32, device=device)
    pages[..., 0] = 0
    pages[..., 1] = 1
    table = torch.arange(8, dtype=torch.int32, device=device).view(1, 8).expand(b, 8).contiguous()
    seqlens = torch.tensor([200, 300], dtype=torch.int32, device=device)
    got = _vs_prepare(
        pages,
        "decode [B,s_q,Hkv,16] s_q_axis=1",
        causal=True,
        seqused_k=seqlens,
        page_table=table,
        s_q_axis=1,
    )
    assert got.shape == (b, s_q, h, TOKEN_TOPK)

    pages_h1 = torch.full((b, s_q, NUM_BLOCKS), -1, dtype=torch.int32, device=device)
    pages_h1[..., 0] = 3
    _vs_prepare(
        pages_h1,
        "decode 64:1 [B,s_q,16]",
        causal=False,
        s_q_axis=1,
    )


def test_output_workspace():
    device = torch.device("cuda")
    blocks = _blocks(3, H_KV, 4, device)
    workspace = torch.full((3, H_KV, TOKEN_TOPK), 7, dtype=torch.int32, device=device)
    gold = prepare_msa128_sparse_token_indices(
        kv_block_indexes=blocks, causal=False, s_q_axis=0
    )
    got = msa128_expand_block_indexes(
        blocks, causal=False, s_q_axis=0, output=workspace
    )
    assert got.data_ptr() == workspace.data_ptr()
    _assert_equal(got, gold, "preallocated output workspace")


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    test_expand_pages()
    test_seqused_and_causal()
    test_page_table_physical()
    test_packed_q_pos()
    test_decode_layout()
    test_output_workspace()
    print("All expand kernel cases passed")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"[FAIL] {e}")
        sys.exit(1)
