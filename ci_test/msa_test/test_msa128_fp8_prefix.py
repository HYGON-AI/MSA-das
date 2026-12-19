"""Valid-prefix boundaries with actual FP8 NaNs in unused KV slots."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import unittest

import torch

from msa import flash_mla_sparse_fwd
from test_msa128_fp8_prefill import prefix_indices, ref_fp8_prefill


class FP8PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    def test_first_invalid_boundaries(self):
        torch.manual_seed(20)
        scale = torch.ones(1, device="cuda")
        for n in list(range(33)) + [33, 63, 64, 65, 127, 128, 129, 2048]:
            with self.subTest(valid=n):
                q = torch.randn(2, 64, 128, device="cuda").to(torch.float8_e4m3fn)
                k = torch.randn(2048, 4, 128, device="cuda").to(q.dtype)
                v = torch.randn_like(k.float()).to(q.dtype)
                # Write the FP8 NaN encoding, rather than casting integer 127.
                # Keep slot 0 finite for the oracle's masked gather at n=0.
                k.view(torch.uint8)[max(n, 1) :].fill_(0x7F)
                v.view(torch.uint8)[max(n, 1) :].fill_(0x7F)
                ids = prefix_indices(2, 2048, n, "cuda")
                out, _, lse = flash_mla_sparse_fwd(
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
                expected, expected_lse = ref_fp8_prefill(
                    q, k, v, ids, 128**-0.5, 1.0, 1.0, 1.0, 1.0
                )
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(
                    torch.equal(torch.isneginf(lse), torch.isneginf(expected_lse))
                )
                if n:
                    relative = float((out.float() - expected).abs().max()) / max(
                        1e-6, float(expected.abs().max())
                    )
                    self.assertLessEqual(relative, 0.05)
                    torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=0)
                else:
                    self.assertEqual(float(out.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
