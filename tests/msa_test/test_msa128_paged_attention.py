"""MSA v1 Top16 selection and direct page attention on gfx938."""

import os
from functools import lru_cache
import unittest
from unittest.mock import patch

import torch

import msa


BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
INT = dict(device="cuda", dtype=torch.int32)


def rand(dtype, *shape):
    return torch.randn(*shape, device="cuda", dtype=BF16).to(dtype)


@lru_cache(maxsize=None)
def scales(dtype):
    if dtype == BF16:
        return {}
    return {name: torch.tensor([value], device="cuda") for name, value in (
        ("q_scale", 0.8), ("k_scale", 1.1), ("v_scale", 0.7), ("p_scale", 256.0)
    )}


def token_oracle(ids, ends, table, batch_ids, pool_size):
    """Resolve each token independently of the fused lookup and Expand."""
    logical = ids.long()
    physical = logical
    if table is not None:
        columns = logical.clamp(0, table.size(1) - 1)
        physical = table[batch_ids[:, None, None], columns].long()
        physical.masked_fill_(logical >= table.size(1), -1)
    offsets = torch.arange(128, device=ids.device)
    pos = logical[..., None] * 128 + offsets
    tokens = physical[..., None] * 128 + offsets
    valid = (pos >= 0) & (pos < ends[:, None, None, None]) & (tokens >= 0) & (tokens < pool_size)
    return torch.where(valid, tokens, -1).flatten(-2).int()


def attention(q, k, v, indices, ends=None, table=None, cu=None, indptr=None):
    kw = scales(q.dtype)
    if q.ndim == 3:
        return msa.flash_mla_sparse_fwd(
            q, k, indices, 128**-0.5, v=v, k_end=ends, page_table=table,
            cu_seqlens_q=cu, kv_page_indptr=indptr, **kw,
        )
    return msa.flash_mla_with_kvcache(
        q, k, table, None, 128, msa.get_mla_metadata()[0], indices=indices,
        v_cache=v, k_end=ends, kv_page_indptr=indptr, is_fp8_kvcache=q.dtype == FP8, **kw,
    )


class PagedAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")
        torch.manual_seed(327)

    def check_selection(self, dtype, batch, q_len, width, nvp, begin, last):
        rows = batch * q_len
        q = rand(dtype, batch, q_len, 4, 128)
        k = rand(dtype, 41, 1, 128, 128)
        table = torch.randint(0, len(k), (batch, width + 5), **INT)[:, :width]
        ends = torch.full((rows,), width * 128 - 1, **INT)
        q_lens = torch.full((batch,), q_len, **INT)
        k_lens = torch.full((batch,), width * 128, **INT)
        opts = dict(num_valid_pages=nvp, force_begin_blocks=begin, force_end_blocks=last)
        scale = {key: val for key, val in scales(dtype).items() if key in ("q_scale", "k_scale")}

        def select():
            return msa.msa128_select_pages(q, k, table, ends, **scale, **opts)

        select()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = select()
        for mode in ("random", "short", "mixed", "ties", "empty"):
            if mode == "short":
                # Exercise a captured wide table with a short visible prefix.
                # Verify8 also accepts non-monotonic row bounds.
                ends.random_(0, min(width, 128) * 128 + 1)
            elif mode == "mixed":
                ends.random_(0, width * 128 + 1)
                ends[::5] = -1
                ends[1::5] = 2**31 - 1
                table.random_(-2, len(k) + 3)
            elif mode == "ties":
                q.zero_()
                ends.fill_(width * 128)
            elif mode == "empty":
                ends.zero_()
            graph.replay()
            valid = (table >= 0) & (table < len(k))
            clipped = ends.clamp(0, width * 128)
            scores = msa.msa128_stage1_page_max(
                q.flatten(0, 1), k, q_lens, k_lens, k_end=clipped,
                kv_indices=torch.where(valid, table, 0).flatten(), max_kv_len=width * 128,
                is_prefill=q_len not in (1, 8), is_decode=q_len == 1, is_verify=q_len == 8,
                **scale,
            )
            invalid = (~valid).T.repeat_interleave(q_len, dim=1)
            scores[:, :width].masked_fill_(invalid, -torch.inf)
            expected = msa.msa128_stage2_topk_select(scores, k_end=clipped, **opts)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_selection_graph(self):
        for dtype in (BF16, FP8):
            for case in (
                (3, 1, 9, 9, 2, 1), (1, 1, 16, 16, 0, 0), (4, 1, 17, 17, 1, 2),
                (8, 8, 129, 127, 4, 2), (2, 8, 1153, 1153, 0, 0), (8, 8, 1153, 1153, 0, 0),
                (2, 37, 256, 256, 8, 8), (1, 129, 513, 513, 0, 0),
                # Prefill groups of 1, 3, 5 and 12 pages on 72 CUs.
                (1, 128, 96, 95, 1, 1), (1, 128, 512, 512, 1, 2),
                (1, 1024, 128, 128, 0, 0), (1, 2048, 512, 511, 1, 2),
                (1, 3, 2049, 2049, 0, 4), (1, 1, 12160, 12160, 16, 0),
            ):
                with self.subTest(dtype=dtype, case=case):
                    self.check_selection(dtype, *case)

    def check_attention(self, dtype, heads, q_len, flat, split):
        prefill = q_len == 5
        batch = 3
        rows = batch * q_len
        q = rand(dtype, rows, 64, 128)
        if not prefill:
            q = q.view(batch, q_len, 64, 128)
        # MiniMax stores token rows within each head. The reference uses
        # the same data with contiguous heads within each token.
        k, v = (rand(dtype, 31, heads, 128, 128) for _ in range(2))
        kr, vr = (t.transpose(1, 2).contiguous() for t in (k, v))
        pages = torch.randint(0, 24, (rows, heads, 16), **INT)
        table = torch.randint(0, len(k), (batch, 24), **INT)
        table[:, 2] = -1
        table[:, 6] = len(k)
        table[:, 10] = 2**31 - 1
        cu = torch.tensor([0, 3, 3, rows], **INT) if prefill else None
        ptr = torch.arange(batch + 1, **INT) * 24 if flat else None
        ends = torch.full((rows,), 3071, **INT)

        def run():
            mapping = table.flatten() if flat else table
            return attention(q, k, v, pages, ends, mapping, cu, ptr)

        with patch.dict(os.environ, {"FLASH_MLA_BF16_MSA_FORCE_SPLITS": str(split)}):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run()
            for mode in ("random", "empty", "partial"):
                if mode == "empty":
                    pages.fill_(-1)
                elif mode == "partial":
                    pages.random_(-1, 26)
                    pages[..., 0] = 2**31 - 1
                    pages[..., 1] = 0
                    table[:, 1] = 4
                    bounds = [-1, 0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2047, 3072, 2**31 - 1]
                    ends.copy_(torch.tensor((bounds * 2)[:rows], **INT))
                    if prefill:
                        cu[1:3] = torch.tensor([1, 8], **INT)
                graph.replay()
                requests = (torch.searchsorted(cu[1:], torch.arange(rows, device="cuda"), right=True)
                            if prefill else torch.arange(batch, device="cuda").repeat_interleave(q_len))
                tokens = token_oracle(pages, ends, table, requests, len(k) * 128)
                if not prefill:
                    tokens = tokens.view(batch, q_len, heads, 2048)
                expected = attention(q, kr, vr, tokens)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_attention_graph(self):
        for dtype, heads in ((FP8, 4), (BF16, 4), (BF16, 1)):
            for q_len, split in ((5, 1), (1, 16), (8, 1), (8, 4)):
                for flat in (True, False):
                    with self.subTest(dtype=dtype, heads=heads, q_len=q_len, split=split, flat=flat):
                        self.check_attention(dtype, heads, q_len, flat, 1 if heads == 1 else split)

    def test_pipeline_graph(self):
        # The indexer and main attention may store the same logical pages
        # in different physical orders. Both maps stay live during replay.
        batch, width = 2, 33
        for dtype in (BF16, FP8):
            for q_len in (1, 8, 17):
                rows = batch * q_len
                iq = rand(dtype, batch, q_len, 4, 128)
                ik = rand(dtype, 48, 1, 128, 128)
                q = rand(dtype, rows, 64, 128)
                k, v = (rand(dtype, 48, 128, 4, 128) for _ in range(2))
                cu = torch.arange(batch + 1, **INT) * q_len if q_len == 17 else None
                if cu is None:
                    q = q.view(batch, q_len, 64, 128)
                itable, table = (torch.randint(0, 48, (batch, width), **INT) for _ in range(2))
                ends = torch.full((rows,), width * 128, **INT)
                scale = {k: v for k, v in scales(dtype).items() if k in ("q_scale", "k_scale")}
                force = dict(force_begin_blocks=2, force_end_blocks=1)

                def run():
                    pages = msa.msa128_select_pages(iq, ik, itable, ends, **force, **scale)
                    return pages, attention(q, k, v, pages, ends, table, cu)

                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = run()
                for live in (width * 128, 257, 0):
                    ends.random_(0, live + 1)
                    ends[0] = live
                    itable.random_(0, 48)
                    table.random_(0, 48)
                    graph.replay()
                    scores = msa.msa128_stage1_page_max(
                        iq.flatten(0, 1), ik, torch.full((batch,), q_len, **INT),
                        torch.full((batch,), width * 128, **INT), k_end=ends,
                        kv_indices=itable.flatten(), max_kv_len=width * 128, is_prefill=cu is not None,
                        is_decode=q_len == 1, is_verify=q_len == 8, **scale,
                    )
                    expected = msa.msa128_stage2_topk_select(
                        scores, k_end=ends, num_valid_pages=width, **force,
                    )
                    requests = torch.arange(batch, device="cuda").repeat_interleave(q_len)
                    tokens = token_oracle(expected, ends, table, requests, len(k) * 128)
                    if cu is None:
                        tokens = tokens.view(batch, q_len, 4, 2048)
                    torch.testing.assert_close(result[0], expected, rtol=0, atol=0)
                    torch.testing.assert_close(result[1], attention(q, k, v, tokens),
                                               rtol=0, atol=0, equal_nan=True)

    def test_single_head_decode(self):
        # Independent FP32 reference for a shared KV head, including the
        # original B=4, Q=1 Decode shape and a partially filled last page.
        batch, width = 4, 128
        q = rand(BF16, batch, 1, 64, 128)
        k, v = (rand(BF16, batch * width, 128, 1, 128) for _ in range(2))
        pages = torch.randint(width - 1, (batch, 1, 16), **INT)
        pages[..., -1] = width - 1
        table = torch.randperm(len(k), **INT).view(batch, width)
        ends = torch.full((batch,), width * 128, **INT)
        request = torch.arange(batch, device="cuda")
        for tail in (128, 63):
            ends.fill_((width - 1) * 128 + tail)
            tokens = token_oracle(pages, ends, table, request, len(k) * 128)
            result = attention(q, k, v, pages, ends, table)
            expanded = attention(q, k, v, tokens.unsqueeze(1))
            torch.testing.assert_close(result, expanded, rtol=0, atol=0)

            rows = tokens[:, 0].long()
            keys = k.view(-1, 128)[rows.clamp_min(0)].float()
            values = v.view(-1, 128)[rows.clamp_min(0)].float()
            logits = q[:, 0].float() @ keys.transpose(1, 2) * (128**-0.5)
            logits.masked_fill_(rows[:, None] < 0, -torch.inf)
            out, lse = result
            torch.testing.assert_close(out[:, 0].float(), logits.softmax(-1) @ values,
                                       rtol=0, atol=0.01)
            torch.testing.assert_close(lse[:, :, 0], logits.logsumexp(-1), rtol=0, atol=1e-4)

    def test_prefill_paged_tile_order(self):
        # Cover the short-pool traversal, both FP8 residency limits and
        # the transition from a full final CTA to a single live query.
        for dtype, rows, pool in (
            (BF16, 257, 16), (FP8, 257, 16), (FP8, 257, 24),
            (FP8, 513, 5), (FP8, 432, 32), (FP8, 433, 32),
        ):
            limit = min(pool * 128, 2048)
            q = rand(dtype, rows, 64, 128)
            k, v = (rand(dtype, pool, 128, 4, 128) for _ in range(2))
            pages = torch.arange(16, **INT).repeat(rows, 4, 1)
            table = torch.arange(pool, **INT).unsqueeze(0)
            ends = torch.full((rows,), limit, **INT)
            batch = torch.zeros(rows, **INT)
            attention(q, k, v, pages, ends, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = attention(q, k, v, pages, ends, table)
            for start in (0, limit - rows):
                ends.copy_(torch.arange(start + 1, start + 1 + rows, **INT))
                table.copy_(torch.randperm(pool, **INT))
                graph.replay()
                tokens = token_oracle(pages, ends, table, batch, len(k) * 128)
                torch.testing.assert_close(actual, attention(q, k, v, tokens),
                                           rtol=0, atol=0, equal_nan=True)

    def test_partial_physical_page(self):
        pages = torch.zeros(3, 4, 16, **INT)
        pages[..., ::2] = -1
        for dtype in (FP8, BF16):
            q = rand(dtype, 3, 64, 128)
            k, v = (rand(dtype, 128, 4, 128) for _ in range(2))
            for length in (1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127):
                ends = torch.tensor([0, 1, length], **INT)
                expected = attention(q, k, v, pages, ends)
                # Test physical clipping independently of the logical bound.
                ends[-1] = 128
                # A masked suffix must never feed a NaN into PV, even at
                # an exact 16-row panel boundary.
                kc, vc = k.clone(), v.clone()
                for cache in (kc, vc):
                    cache[length:].view(torch.uint8).fill_(0xff)
                actual = attention(q, kc[:length], vc[:length], pages, ends)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_large_bf16_cache(self):
        free = torch.cuda.mem_get_info()[0]
        if free < 4 * 1024**3:
            self.skipTest("Needs 4 GiB of free device memory")
        # A 4 GiB offset also exceeds the range of signed BF16 element offsets.
        last = 32768 if free >= 6 * 1024**3 else 16384
        cache = torch.empty((last + 1, 128, 4, 128), device="cuda", dtype=BF16)
        page = rand(BF16, 1, 128, 4, 128)
        cache[0].zero_()
        cache[-1:].copy_(page)
        q = rand(BF16, 1, 1, 64, 128)
        ids = torch.full((1, 4, 16), -1, **INT)
        ids[..., 0] = 0
        ends = torch.tensor([128], **INT)
        tokens = torch.full((1, 4, 2048), -1, **INT)
        tokens[..., :128] = last * 128 + torch.arange(128, **INT)
        for split in (0, 1, 32):
            query = q[0] if split == 0 else q
            indices = tokens if split == 0 else tokens.unsqueeze(0)
            with patch.dict(os.environ, {"FLASH_MLA_BF16_MSA_FORCE_SPLITS": str(split or 1)}):
                expected = attention(query, page, page, ids, ends)
                actual = attention(query, cache, cache, ids, ends, torch.tensor([[last]], **INT))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(attention(query, cache, cache, indices),
                                           expected, rtol=0, atol=0)

    def test_invalid_inputs(self):
        q = rand(BF16, 2, 64, 128)
        k = rand(BF16, 128, 4, 128)
        ids = torch.zeros(2, 4, 16, **INT)
        ends = torch.ones(2, **INT)
        with self.assertRaisesRegex(ValueError, "k_end"):
            attention(q, k, k, ids)
        with self.assertRaisesRegex(RuntimeError, "k_end"):
            attention(q, k, k, ids, ends[:1])
        with self.assertRaisesRegex(RuntimeError, "page_table"):
            attention(q, k, k, ids, ends, torch.zeros(2, 8, **INT))
        with self.assertRaisesRegex(RuntimeError, "16-byte"):
            misaligned = rand(BF16, q.numel() + 1)[1:].view_as(q)
            attention(misaligned, k, k, ids, ends)
        with self.assertRaisesRegex(RuntimeError, "forced"):
            msa.msa128_select_pages(
                rand(BF16, 1, 2, 4, 128), rand(BF16, 1, 1, 128, 128),
                torch.zeros(1, 1, **INT), ends, force_begin_blocks=17,
            )


if __name__ == "__main__":
    unittest.main()
