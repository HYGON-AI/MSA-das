"""Stage2 opt-in bounds: exact legacy indices and live graph inputs."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import unittest

import torch

from msa import msa128_stage2_topk_select as select


class LiveTopKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    def setUp(self):
        torch.manual_seed(20261027)

    def check(self, k, q, h=4, mode="random", force=(0, 0), output=False):
        scores = torch.randn(h, k, q, device="cuda")
        ends = torch.linspace(0, k * 128, q, device="cuda").to(torch.int32)
        if q == 1:
            ends.fill_(max(17, k // 2) * 128)
        if mode == "ties":
            scores.zero_()
        elif mode == "masked":
            scores.fill_(-float("inf"))
        elif mode == "nan":
            scores[0, 0, 0] = float("nan")
        elif mode == "intmax":
            ends.fill_(torch.iinfo(torch.int32).max)
        pages = (ends.long().clamp_min(0) + 127) // 128
        scores.masked_fill_(
            torch.arange(k, device="cuda")[None, :, None] >= pages[None, None, :],
            -float("inf"),
        )
        nvp = max(1, k - 3)
        scores[:, nvp:] = -float("inf")
        kwargs = dict(
            num_valid_pages=nvp, force_begin_blocks=force[0], force_end_blocks=force[1]
        )
        expected = select(scores, **kwargs)
        buf = (
            torch.empty((q, h, 16), dtype=torch.int32, device="cuda")
            if output
            else None
        )
        actual = select(scores, **kwargs, output=buf, k_end=ends)
        self.assertTrue(torch.equal(actual, expected), (k, q, h, mode, force, output))
        if output:
            self.assertEqual(buf.data_ptr(), actual.data_ptr())

    def test_shape_and_tie_sweep(self):
        for k in (1, 16, 17, 127, 128, 1024, 8193, 12287):
            for q in (1, 8, 48, 128):
                for mode in ("random", "ties", "masked", "intmax", "nan"):
                    with self.subTest(k=k, q=q, mode=mode):
                        self.check(k, q, mode=mode)

    def test_legacy_fallback_and_force(self):
        for h, q in ((1, 8), (8, 8), (4, 129), (4, 8)):
            for force in ((0, 0), (1, 0), (0, 5), (8, 8)):
                for output in (False, True):
                    with self.subTest(h=h, q=q, force=force, output=output):
                        self.check(1024, q, h, force=force, output=output)

    def test_bad_bounds_rejected(self):
        scores = torch.zeros(4, 128, 8, device="cuda")
        for ends in (
            torch.zeros(8, dtype=torch.int32),
            torch.zeros(8, device="cuda"),
            torch.zeros(7, dtype=torch.int32, device="cuda"),
            torch.zeros(16, dtype=torch.int32, device="cuda")[::2],
        ):
            with self.assertRaises(RuntimeError):
                select(scores, k_end=ends)

    def test_graph_updated_bounds_and_scores(self):
        scores = torch.randn(4, 8193, 8, device="cuda")
        ends = torch.full((8,), 32768, dtype=torch.int32, device="cuda")
        scores[:, 256:] = -float("inf")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                select(scores, k_end=ends)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = select(scores, k_end=ends)
        for live in (0, 1, 2048, 65536, 147456, 2147483647):
            scores.normal_()
            ends.fill_(live)
            scores[:, min(8193, (live + 127) // 128) :] = -float("inf")
            graph.replay()
            self.assertTrue(torch.equal(actual, select(scores)), live)


if __name__ == "__main__":
    unittest.main()
