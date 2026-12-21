"""Check Stage3 graph replay, masked rows and the public LSE layout."""

import os
import unittest
from unittest.mock import patch

import torch

from msa import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata


class Stage3GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    def check_replay(self, dtype, splits):
        # A single live token makes the exact score, LSE and output known.
        # Give every query and head a different score to detect transposes.
        b, s = 2, 3
        fp8 = dtype == torch.float8_e4m3fn
        q = torch.zeros(b * s, 64, 128, device="cuda")
        q[:, :, 0] = torch.arange(b * s, device="cuda")[:, None] + 1
        q[:, :, 1] = torch.arange(64, device="cuda") % 8
        k = torch.zeros(2048, 4, 128, device="cuda")
        k[:, :, 0] = 1
        k[:, :, 1] = torch.arange(4, device="cuda") + 1
        v = torch.arange(4, device="cuda", dtype=torch.float32)[None, :, None] + 1
        v = v.expand_as(k).contiguous()
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
        ids = torch.full((b * s, 4, 2048), -1, dtype=torch.int32, device="cuda")
        scales = {}
        if fp8:
            scales = {
                name: torch.tensor([value], dtype=torch.float32, device="cuda")
                for name, value in (("q_scale", 0.5), ("k_scale", 0.25),
                                    ("v_scale", 1.5), ("p_scale", 1.0))
            }
        sm_scale = 0.125
        meta, _ = get_mla_metadata()

        def call():
            if not splits:
                return flash_mla_sparse_fwd(q, k, ids, sm_scale, v=v, **scales)
            return flash_mla_with_kvcache(
                q.view(b, s, 64, 128), k.view(-1, 128, 4, 128), None, None, 128, meta,
                indices=ids.view(b, s, 4, 2048), v_cache=v.view(-1, 128, 4, 128),
                softmax_scale=sm_scale, is_fp8_kvcache=fp8, **scales,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            call()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = call()

        heads = torch.arange(64, device="cuda") // 16
        score = (q.float() * k[0].float()[heads]).sum(-1) * sm_scale
        expected = v[0].float()[heads] * (1.5 if fp8 else 1.0)
        if fp8:
            score *= 0.5 * 0.25
        for slot in (0, 1024, 2016, None):
            ids.fill_(-1)
            if slot is not None:
                ids[1:, :, slot] = 0
                ids[1, 1, slot] = -1
            graph.replay()
            live = (ids >= 0).any(-1)[:, heads]
            want_lse = score.masked_fill(~live, -torch.inf)
            want_out = torch.where(live[..., None], expected, 0).bfloat16()
            if splits:
                out, lse = result
                self.assertTrue(lse.is_contiguous())
                self.assertEqual(lse.shape, (b, 64, s))
                lse = lse.transpose(1, 2).reshape(b * s, 64)
            else:
                out, maximum, lse = result
                torch.testing.assert_close(maximum, want_lse)
            torch.testing.assert_close(lse, want_lse)
            torch.testing.assert_close(out.reshape_as(want_out), want_out, atol=0, rtol=0)

    def test_one_kv_head_with_padded_lookahead(self):
        q = torch.ones(5, 64, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.ones(4096, 1, 128, device="cuda", dtype=q.dtype)
        ids = torch.full((5, 1, 2048), -1, dtype=torch.int32, device="cuda")
        ids[1:, 0, 1024] = 1
        out, maximum, lse = flash_mla_sparse_fwd(q, k, ids, 1 / 128)
        expected = torch.ones_like(lse)
        expected[0].fill_(-torch.inf)
        torch.testing.assert_close(maximum, expected)
        torch.testing.assert_close(lse, expected)
        torch.testing.assert_close(out[0], torch.zeros_like(out[0]))
        torch.testing.assert_close(out[1:], torch.ones_like(out[1:]))

    def test_prefill_and_decode_replay(self):
        with patch.dict(os.environ):
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                for splits in (0, 1, 2, 4, 8, 16, 32):
                    if splits == 32 and dtype == torch.float8_e4m3fn:
                        continue
                    with self.subTest(dtype=dtype, splits=splits):
                        os.environ["FLASH_MLA_BF16_MSA_FORCE_SPLITS"] = str(splits or 1)
                        self.check_replay(dtype, splits)


if __name__ == "__main__":
    unittest.main()
