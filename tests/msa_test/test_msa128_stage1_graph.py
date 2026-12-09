"""Stage1 graph capture and replay regression tests for gfx938.

Run with python3 tests/msa_test/test_msa128_stage1_graph.py after rebuilding msa.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import gc
import functools
import os
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


def reference_scores(query, key, query_lengths, kv_lengths, output_shape,
                     page_ids=None, offsets=None, key_end=None, causal=True):
    expected = torch.full(output_shape, -float("inf"), device=query.device)
    query_heads = query.shape[1]
    kv_heads = key.shape[1]
    query_start = 0
    key_start = 0
    page_start = 0
    for request, (query_length, kv_length) in enumerate(zip(query_lengths, kv_lengths)):
        page_count = (kv_length + 127) // 128
        if page_ids is None:
            request_key = key[key_start:key_start + kv_length]
        else:
            physical_pages = page_ids[page_start:page_start + page_count].long()
            request_key = key.index_select(0, physical_pages).transpose(1, 2)
            request_key = request_key.reshape(page_count * 128, kv_heads, 128)[:kv_length]
        if query_length and kv_length:
            request_query = query[query_start:query_start + query_length].float()
            positions = torch.arange(query_length, device=query.device)
            if key_end is not None:
                boundaries = key_end[query_start:query_start + query_length]
            elif offsets is not None:
                boundaries = positions + offsets[request] + 1
            elif causal:
                boundaries = positions + max(0, kv_length - query_length) + 1
            else:
                boundaries = torch.full_like(positions, kv_length)
            for page in range(page_count):
                page_begin = page * 128
                page_end = min(page_begin + 128, kv_length)
                key_tile = request_key[page_begin:page_end].float()
                key_tile = key_tile.repeat_interleave(query_heads // kv_heads, dim=1)
                logits = torch.einsum("qhd,khd->qhk", request_query, key_tile)
                key_positions = torch.arange(page_begin, page_end, device=query.device)
                logits.masked_fill_(key_positions[None, None, :] >= boundaries[:, None, None],
                                    -float("inf"))
                expected[:, page, query_start:query_start + query_length] = logits.amax(-1).T
        query_start += query_length
        key_start += kv_length
        page_start += page_count
    return expected


from test_msa128_stage1_prefill_bf16_acc import PHASE, PHASE_FLAGS


@unittest.skipIf(torch is None, "PyTorch is not installed")
class Stage1GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("Requires a gfx938 device")
        arch = str(torch.cuda.get_device_properties(0).gcnArchName)
        if not arch.startswith("gfx938"):
            raise unittest.SkipTest(f"Requires gfx938, got {arch}")
        import msa
        cls.stage1 = staticmethod(functools.partial(msa.msa128_stage1_page_max, **PHASE_FLAGS))
        torch.backends.cuda.matmul.allow_tf32 = False

    def setUp(self):
        torch.manual_seed(42)

    def capture(self, call):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = call()
        return graph, output

    def assert_scores(self, actual, expected):
        self.assertTrue(torch.equal(torch.isneginf(actual), torch.isneginf(expected)))
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-3)

    def test_original_reproducer_and_changed_inputs(self):
        query = torch.zeros((16, 4, 128), device="cuda", dtype=torch.bfloat16)
        key = torch.zeros((128, 1, 128), device="cuda", dtype=torch.bfloat16)
        graph, output = self.capture(lambda: self.stage1(query, key))
        gc.collect()
        for value in (0, 1, 2, 0):
            with self.subTest(value=value):
                query.fill_(value)
                key.fill_(1)
                graph.replay()
                expected = torch.full_like(output, -float("inf"))
                expected[:, 0, :] = value * 128
                self.assert_scores(output, expected)

    def test_cpu_packed_lengths_across_metadata_chunks(self):
        query_lengths = [1 + request % 2 for request in range(17)]
        kv_lengths = [127 + request for request in range(17)]
        query = torch.randn((sum(query_lengths), 4, 128), device="cuda", dtype=torch.bfloat16)
        key = torch.randn((sum(kv_lengths), 1, 128), device="cuda", dtype=query.dtype)
        query_lens = torch.tensor(query_lengths, dtype=torch.int32)
        kv_lens = torch.tensor(kv_lengths, dtype=torch.int32)
        graph, output = self.capture(lambda: self.stage1(query, key, query_lens, kv_lens))
        gc.collect()
        for _ in range(3):
            query.normal_()
            key.normal_()
            graph.replay()
            expected = reference_scores(query, key, query_lengths, kv_lengths, output.shape)
            self.assert_scores(output, expected)

    def test_cpu_paged_lengths_and_shuffled_pages(self):
        query_lengths = [3, 2]
        kv_lengths = [129, 1025]
        query = torch.randn((5, 8, 128), device="cuda", dtype=torch.bfloat16)
        key = torch.randn((11, 2, 128, 128), device="cuda", dtype=query.dtype)
        page_ids = torch.randperm(11, device="cuda", dtype=torch.int32)
        query_lens = torch.tensor(query_lengths, dtype=torch.int32)
        kv_lens = torch.tensor(kv_lengths, dtype=torch.int32)
        offsets = torch.tensor([-1, 1023], dtype=torch.int32)
        graph, output = self.capture(lambda: self.stage1(
            query, key, query_lens, kv_lens, kv_indices=page_ids, qo_offset=offsets))
        for _ in range(3):
            page_ids.copy_(torch.randperm(11, device="cuda", dtype=torch.int32))
            query.normal_()
            graph.replay()
            expected = reference_scores(query, key, query_lengths, kv_lengths,
                                        output.shape, page_ids=page_ids, offsets=[-1, 1023])
            self.assert_scores(output, expected)

    def test_cuda_offsets_without_capacity(self):
        query = torch.randn((4, 4, 128), device="cuda", dtype=torch.bfloat16)
        key = torch.randn((257, 1, 128), device="cuda", dtype=query.dtype)
        offsets = torch.zeros(1, device="cuda", dtype=torch.int32)
        graph, output = self.capture(lambda: self.stage1(query, key, qo_offset=offsets))
        for offset in (0, 256, -3, 32):
            with self.subTest(offset=offset):
                offsets.fill_(offset)
                graph.replay()
                expected = reference_scores(query, key, [4], [257], output.shape, offsets=[offset])
                self.assert_scores(output, expected)

    def test_cuda_key_end_replay(self):
        query = torch.randn((4, 4, 128), device="cuda", dtype=torch.bfloat16)
        key = torch.randn((257, 1, 128), device="cuda", dtype=query.dtype)
        key_end = torch.zeros(4, device="cuda", dtype=torch.int32)
        graph, output = self.capture(lambda: self.stage1(query, key, k_end=key_end))
        for boundaries in ([1, 2, 3, 4], [128, 128, 257, 257], [0, 0, 0, 0]):
            with self.subTest(boundaries=boundaries):
                key_end.copy_(torch.tensor(boundaries, device="cuda", dtype=torch.int32))
                graph.replay()
                expected = reference_scores(query, key, [4], [257], output.shape, key_end=key_end)
                self.assert_scores(output, expected)

    def run_dynamic_lengths(self, paged):
        capacity = 16385 if paged else 1025
        query = torch.randn((5, 4, 128), device="cuda", dtype=torch.bfloat16)
        pages = 2 * ((capacity + 127) // 128)
        key_shape = (pages, 1, 128, 128) if paged else (2 * capacity, 1, 128)
        key = torch.randn(key_shape, device="cuda", dtype=query.dtype)
        page_ids = torch.randperm(pages, device="cuda", dtype=torch.int32) if paged else None
        query_lens = torch.zeros(2, device="cuda", dtype=torch.int32)
        kv_lens = torch.zeros(2, device="cuda", dtype=torch.int32)
        query_offsets = torch.zeros(2, device="cuda", dtype=torch.int32) if paged else None
        graph, output = self.capture(lambda: self.stage1(
            query, key, query_lens, kv_lens, kv_indices=page_ids,
            qo_offset=query_offsets, max_kv_len=capacity))
        self.assertEqual(tuple(output.shape), (4, 256 if paged else 128, 5))
        output_address = output.data_ptr()
        cases = [
            ([2, 3], [127, 128]),
            ([1, 4], [129, 1024]),
            ([3, 2], [1025, capacity]),
        ]
        if paged:
            cases.extend((([2, 3], [1536, 1536]), ([1, 4], [1537, 1537])))
        cases.extend((
            ([0, 2], [0, 129]),
            ([0, 0], [0, 0]),
            ([2, 3], [128, 0]),
        ))
        for query_lengths, kv_lengths in cases:
            with self.subTest(paged=paged, query_lengths=query_lengths, kv_lengths=kv_lengths):
                query_lens.copy_(torch.tensor(query_lengths, device="cuda", dtype=torch.int32))
                kv_lens.copy_(torch.tensor(kv_lengths, device="cuda", dtype=torch.int32))
                if page_ids is not None:
                    page_ids.copy_(torch.randperm(pages, device="cuda", dtype=torch.int32))
                offsets = None
                if query_offsets is not None:
                    offsets = [kv_length - query_length
                               for query_length, kv_length in zip(query_lengths, kv_lengths)]
                    query_offsets.copy_(torch.tensor(offsets, device="cuda", dtype=torch.int32))
                query.normal_()
                graph.replay()
                self.assertEqual(output.data_ptr(), output_address)
                expected = reference_scores(query, key, query_lengths, kv_lengths,
                                            output.shape, page_ids=page_ids, offsets=offsets)
                self.assert_scores(output, expected)

    def test_cuda_packed_lengths_grow_and_shrink(self):
        self.run_dynamic_lengths(paged=False)

    def test_cuda_paged_lengths_cross_page_and_work_boundaries(self):
        self.run_dynamic_lengths(paged=True)

    def test_cpu_lengths_with_capacity(self):
        query = torch.randn((4, 4, 128), device="cuda", dtype=torch.bfloat16)
        key = torch.randn((1024, 1, 128), device="cuda", dtype=query.dtype)
        query_lens = torch.tensor([1, 2], dtype=torch.int32)
        kv_lens = torch.tensor([129, 257], dtype=torch.int32)
        graph, output = self.capture(lambda: self.stage1(
            query, key, query_lens, kv_lens, causal=False, max_kv_len=1024))
        graph.replay()
        expected = reference_scores(query, key, [1, 2], [129, 257], output.shape, causal=False)
        self.assert_scores(output, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
