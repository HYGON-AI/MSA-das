"""Run separately with MSA_STAGE1_KERNEL=v6, v6_64, and v6_pair (is_prefill)."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import functools
import unittest

import torch

from msa import msa128_stage1_page_max
from test_msa128_stage1_prefill_bf16_acc import PHASE_FLAGS
from test_msa128_stage1_graph import reference_scores

stage1 = functools.partial(msa128_stage1_page_max, **PHASE_FLAGS)


class Stage1VerifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    def check(self, b, shared, uneven=False, graph=False, bounded=False):
        torch.manual_seed(1123)
        qlens = [8] * b
        klens = [1025] * b
        if uneven:
            qlens[-1] = 3
            klens[-1] = 777
        pages = [(n + 127) // 128 for n in klens]
        q = torch.randn(sum(qlens), 4, 128, dtype=torch.bfloat16, device="cuda")
        key = torch.randn(sum(pages), 1, 128, 128, dtype=q.dtype, device="cuda")
        ids = torch.arange(sum(pages), dtype=torch.int32, device="cuda")
        if shared:
            start = 0
            for i, n in enumerate(pages):
                if i % 2 == 1 and n == pages[i - 1]:
                    # Alternate shared and private physical pages within a pair.
                    ids[start : start + n : 2] -= pages[i - 1]
                start += n
        qt = torch.tensor(qlens, dtype=torch.int32)
        kt = torch.tensor(klens, dtype=torch.int32)
        if bounded:
            qt, kt = qt.cuda(), kt.cuda()
        # Monotone within each request, different/reset bounds across requests.
        ends = torch.cat(
            [
                torch.arange(n, device="cuda", dtype=torch.int32)
                + (129 if i % 2 else k - n)
                for i, (n, k) in enumerate(zip(qlens, klens))
            ]
        )

        def call():
            return stage1(
                q,
                key,
                qt,
                kt,
                kv_indices=ids,
                k_end=ends,
                max_kv_len=1100 if bounded else None,
            )

        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    call()
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                actual = call()
        for replay in range(3 if graph else 1):
            if graph:
                q.normal_()
                key.normal_()
                ids.copy_(ids.roll(1))
                ends.sub_(7).clamp_min_(0)
                g.replay()
            else:
                actual = call()
            expected = reference_scores(
                q, key, qlens, klens, actual.shape, page_ids=ids, key_end=ends
            )
            self.assertTrue(
                torch.equal(torch.isneginf(actual), torch.isneginf(expected))
            )
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-3)

    def test_pair_and_fallback(self):
        for b in (1, 2, 4, 6, 8):
            for shared in (False, True):
                for uneven in (False, True):
                    with self.subTest(b=b, shared=shared, uneven=uneven):
                        self.check(b, shared, uneven)

    def test_graph_shared_private_live_inputs(self):
        for bounded in (False, True):
            for b in (6, 8):
                with self.subTest(b=b, bounded=bounded):
                    self.check(b, True, graph=True, bounded=bounded)


if __name__ == "__main__":
    unittest.main()
