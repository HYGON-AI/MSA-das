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
        for k in (1, 16, 17, 127, 128, 512, 513, 768, 1024, 1153, 1280, 8193, 12287):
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

    def test_legacy_frontier_ids(self):
        # Frozen on gfx938 at aeecd0f. Padding the same 256 live scores
        # changes the legacy wave partition and therefore the winning IDs.
        for k, tail in (
            (128, [64, 69, 74, 79]),
            (256, [129, 134, 139, 159]),
            (512, [99, 114, 119, 124]),
            (1152, [99, 114, 119, 124]),
            (8193, [99, 114, 119, 124]),
        ):
            pages = min(256, k)
            x = torch.arange(k, dtype=torch.float32, device="cuda").remainder_(5)
            x[pages:] = -torch.inf
            expected = torch.tensor(list(range(4, 60, 5)) + tail, device="cuda", dtype=torch.int32)
            for q in (1, 64, 129):
                scores = x[None, :, None].expand(4, k, q).contiguous()
                ends = torch.full((q,), pages * 128, device="cuda", dtype=torch.int32)
                buf = torch.empty((q, 4, 16), dtype=torch.int32, device="cuda")
                for bounds in (None, ends):
                    with self.subTest(k=k, q=q, bounded=bounds is not None):
                        buf.fill_(-2)
                        actual = select(scores, k_end=bounds, output=buf)
                        self.assertEqual(actual.data_ptr(), buf.data_ptr())
                        self.assertTrue(torch.equal(actual, expected.expand_as(actual)))

    def test_dense_cutoff_across_partitions(self):
        # Frozen legacy IDs with a forced prefix. Partition 0 has nine
        # winners, so the merge needs the first seven from partition 2.
        for k, start in ((1152, 640), (2048, 1024)):
            for q in (8, 65):
                with self.subTest(k=k, q=q):
                    scores = torch.zeros((4, k, q), device="cuda")
                    scores[:, [3, 12, 27, 45, 66, 104, 122]] = 1
                    scores[:, start + 5:start + 8] = 1
                    scores[:, start + 64:start + 128:2] = 1
                    # An overflowing second chunk, a late strict winner,
                    # and a NaN in the last chunk share the same CTA.
                    scores[:, :, 1::4] = 0
                    scores[:, 64:128, 1::4] = 1
                    scores[:, -1, 2::4] = 2
                    scores[:, -1, 3::4] = torch.nan
                    prefix = [0, 1, 3, 12, 27, 45, 66, 104, 122]
                    tied = prefix + [start + i for i in (5, 6, 7, 70, 72, 74, 76)]
                    late = prefix + [start + i for i in (5, 7, 70, 72, 74, 76)] + [k - 1]
                    expected = (tied, [0, 1] + list(range(66, 80)), late, tied)
                    ends = torch.full((q,), k * 128, device="cuda", dtype=torch.int32)
                    ids = select(scores, force_begin_blocks=2, k_end=ends)
                    for offset, row in enumerate(expected):
                        ref = torch.tensor(row, device="cuda", dtype=torch.int32)
                        actual = ids[offset::4]
                        self.assertTrue(torch.equal(actual, ref.expand_as(actual)), offset)

    def test_mixed_rows(self):
        # Combine ties, masked rows and unique ranks in one workgroup.
        for k, q in ((1152, 129), (1281, 257), (8193, 8)):
            scores = torch.arange(k, device="cuda", dtype=torch.float32)
            scores = scores[None, :, None].expand(4, k, q).contiguous()
            scores[:, :, 1::4] = -torch.inf
            scores[:, :, 2::4] = 0
            scores[:, :256, 3::4] = scores[:, :256, 3::4].remainder(5)
            scores[:, 256:, 3::4] = -torch.inf
            ids = select(scores)
            first = torch.arange(16, dtype=torch.int32, device="cuda")
            last = first + k - 16
            tied = torch.tensor(list(range(4, 60, 5)) + [99, 114, 119, 124],
                                dtype=torch.int32, device="cuda")
            for offset, expected in enumerate((last, first, first, tied)):
                result = ids[offset::4]
                self.assertTrue(torch.equal(result, expected.expand_as(result)), (k, q, offset))

    def test_short_rows_match_legacy_with_mixed_tails(self):
        # Adjacent queries can use different lengths. Include a partial
        # group and both sides of the four-rows-per-wave dispatch.
        for k in (128, 129, 256):
            for q in (4, 127, 128, 129):
                scores = torch.randint(-3, 4, (4, k, q), device="cuda").float()
                pages = torch.tensor([32, 64, k, 0], device="cuda", dtype=torch.int32)
                pages = pages[torch.arange(q, device="cuda") % 4]
                ends = pages * 128
                scores.masked_fill_(torch.arange(k, device="cuda")[:, None] >= pages, -torch.inf)
                scores[:, 2, 2::4] = torch.nan
                for valid, suffix in ((k, 0), (k, 3), (32, 0)):
                    with self.subTest(k=k, q=q, valid=valid, suffix=suffix):
                        opts = dict(num_valid_pages=valid, k_end=ends,
                                    force_begin_blocks=2, force_end_blocks=suffix)
                        # Overlap selects the original three-kernel path.
                        copy = scores.clone()
                        buf = copy.view(torch.int32).flatten()[:q * 4 * 16].view(q, 4, 16)
                        expected = select(copy, output=buf, **opts)
                        actual = select(scores, **opts)
                        self.assertTrue(torch.equal(actual, expected))

    def test_overlapping_views(self):
        scores = torch.randn(4, 1152, 64, device="cuda")
        expected = select(scores)
        buf = torch.empty_like(expected)
        ends = buf.flatten()[:64].fill_(1152 * 128)
        self.assertTrue(torch.equal(select(scores, k_end=ends, output=buf), expected))
        buf = scores.view(torch.int32).flatten()[:expected.numel()].view_as(expected)
        self.assertTrue(torch.equal(select(scores, output=buf), expected))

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
        for k, q in ((16, 17), (128, 129), (256, 131), (512, 8), (513, 63), (512, 65),
                     (8193, 8), (1152, 65), (1153, 65), (1281, 257), (2049, 257)):
            with self.subTest(k=k, q=q):
                self.check_graph(k, q)

    def check_graph(self, k, q):
        scores = torch.randn(4, k, q, device="cuda")
        ends = torch.full((q,), 32768, dtype=torch.int32, device="cuda")
        scores[:, 256:] = -float("inf")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                select(scores, k_end=ends)
        torch.cuda.current_stream().wait_stream(stream)
        buf = torch.empty((q, 4, 16), device="cuda", dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = select(scores, k_end=ends)
            preallocated = select(scores, k_end=ends, output=buf)
        self.assertEqual(preallocated.data_ptr(), buf.data_ptr())
        for live in (0, 1, 2048, 65536, 147456, 2147483647):
            scores.normal_()
            ends.fill_(live)
            scores[:, min(k, (live + 127) // 128) :] = -float("inf")
            buf.fill_(-2)
            graph.replay()
            expected = select(scores)
            self.assertTrue(torch.equal(actual, expected), live)
            self.assertTrue(torch.equal(buf, expected), live)


if __name__ == "__main__":
    unittest.main()
