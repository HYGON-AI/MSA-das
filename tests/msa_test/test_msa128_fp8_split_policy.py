"""FP8 split override checks, independent quantization-aware reference.

The FLASH_MLA_MSA128_FP8_SPLIT_POLICY / "verify8" opt-in heuristic was
removed from run_msa128_fp8. The default uses b * s_q, with
FLASH_MLA_BF16_MSA_FORCE_SPLITS and the explicit num_splits tensor
available as runtime overrides.
"""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import os
import unittest

import torch

from msa import flash_mla_with_kvcache, get_mla_metadata
from test_msa128_fp8_decode import prefix_indices, ref_fp8_decode


class FP8SplitPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    def setUp(self):
        self.saved = os.environ.get("FLASH_MLA_BF16_MSA_FORCE_SPLITS")
        os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
        torch.manual_seed(88)

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
        else:
            os.environ["FLASH_MLA_BF16_MSA_FORCE_SPLITS"] = self.saved

    def inputs(self, b, s=8, valid=257):
        q = torch.randn(b, s, 64, 128, device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn(16, 128, 4, 128, device="cuda").to(q.dtype)
        v = torch.randn_like(k.float()).to(q.dtype)
        ids = prefix_indices(b, s, valid, 2048, "cuda")
        scale = torch.ones(1, device="cuda")
        return q, k, v, ids, scale

    def call(self, data, splits=None):
        q, k, v, ids, scale = data
        meta, _ = get_mla_metadata()
        ns = (
            None if splits is None else torch.tensor([splits], dtype=torch.int32)
        )  # CPU scalar: capture-free explicit override
        return flash_mla_with_kvcache(
            q,
            k,
            None,
            None,
            128,
            meta,
            num_splits=ns,
            softmax_scale=128**-0.5,
            is_fp8_kvcache=True,
            indices=ids,
            v_cache=v,
            q_scale=scale,
            k_scale=scale,
            v_scale=scale,
            p_scale=scale,
        )

    def test_default_small_batch_is_supported(self):
        # One query token defaults to 16 splits.
        data = self.inputs(1, 1)
        actual = self.call(data)
        expected = self.call(data, 16)
        for a, b in zip(actual, expected):
            self.assertTrue(torch.equal(a, b))

    def test_independent_reference(self):
        cases = [(1, splits) for splits in (1, 2, 4, 8)]
        cases += [(4, 1), (4, 4)]  # Four-token CTA, with and without combine.
        for s_q, splits in cases:
            for valid in (0, 1, 257, 2048):
                data = self.inputs(1, s_q, valid)
                out, lse = self.call(data, splits)
                q, k, v, ids, _ = data
                ref_o, ref_lse = ref_fp8_decode(
                    q, k, v, ids, 128**-0.5, 1.0, 1.0, 1.0, 1.0, splits
                )
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(
                    torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))
                )
                if valid:
                    self.assertLessEqual(
                        float((out.float() - ref_o).abs().max())
                        / max(1e-6, float(ref_o.abs().max())),
                        0.05,
                    )
                    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=0)
                else:
                    self.assertEqual(float(out.abs().max()), 0.0)

    def test_bad_explicit_splits(self):
        data = self.inputs(1, 1)
        # 16 is no longer invalid (cap raised 8->16); 0/3/32 still are.
        # SPLIT_POLICY validation ("invalid" string -> RuntimeError) was
        # removed along with the verify8 opt-in policy itself; nothing left
        # to assert there.
        for splits in (0, 3, 32):
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                self.call(data, splits)


if __name__ == "__main__":
    unittest.main()
