"""FP8 prefill graph replay across live/empty tiles and mixed query prefixes."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import unittest

import torch

from msa import flash_mla_sparse_fwd
from test_msa128_fp8_prefill import ref_fp8_prefill


class FP8PrefillGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    def test_updated_qkv_and_mixed_prefixes(self):
        torch.manual_seed(93)
        q = torch.randn(4, 64, 128, device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn(2048, 4, 128, device="cuda").to(q.dtype)
        v = torch.randn_like(k.float()).to(q.dtype)
        ids = (
            torch.arange(2048, dtype=torch.int32, device="cuda")
            .expand(4, 4, -1)
            .contiguous()
        )
        scale = torch.ones(1, device="cuda")

        def call():
            return flash_mla_sparse_fwd(
                q,
                k,
                ids,
                sm_scale=128**-0.5,
                d_v=128,
                v=v,
                q_scale=scale,
                k_scale=scale,
                v_scale=scale,
                p_scale=scale,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, _, lse = call()
        for counts in (
            (0, 1, 31, 32),
            (33, 64, 2048, 0),
            (0, 0, 0, 0),
            (2048, 33, 1, 129),
        ):
            for tensor in (q, k, v):
                tensor.copy_(torch.randn_like(tensor.float()).to(tensor.dtype))
            ids.fill_(-1)
            for query, n in enumerate(counts):
                ids[query, :, :n] = torch.arange(n, device="cuda")
            graph.replay()
            expected, expected_lse = ref_fp8_prefill(
                q, k, v, ids, 128**-0.5, 1.0, 1.0, 1.0, 1.0
            )
            self.assertTrue(torch.isfinite(out).all(), counts)
            relative = float((out.float() - expected).abs().max()) / max(
                1e-6, float(expected.abs().max())
            )
            self.assertLessEqual(relative, 0.05, counts)
            self.assertTrue(
                torch.equal(torch.isneginf(lse), torch.isneginf(expected_lse))
            )
            live = torch.isfinite(expected_lse)
            torch.testing.assert_close(lse[live], expected_lse[live], atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
