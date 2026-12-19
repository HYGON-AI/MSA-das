"""The common BF16 heuristic must not select unsupported implicit FP8 splits."""

# Keep standalone scripts able to import MSA and shared test helpers.
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[0]),
                  str(_Path(__file__).resolve().parents[1])]


import os
import unittest
from unittest.mock import patch

import torch

from msa import flash_mla_with_kvcache, get_mla_metadata
from test_msa128_fp8_decode import prefix_indices


class FP8DefaultSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not str(
            torch.cuda.get_device_properties(0).gcnArchName
        ).startswith("gfx938"):
            raise unittest.SkipTest("Requires gfx938")

    # (b, s_q, expected splits) for the batch-times-query policy.
    CASES = (
        (1, 1, 16),
        (4, 8, 4),
        (8, 8, 4),
        (12, 8, 2),
        (16, 8, 1),
    )

    def test_small_batch_default_and_explicit_rejection(self):
        with patch.dict(os.environ):
            os.environ.pop("FLASH_MLA_BF16_MSA_FORCE_SPLITS", None)
            os.environ.pop("FLASH_MLA_MSA128_FP8_SPLIT_POLICY", None)
            torch.manual_seed(98)
            k = torch.randn(16, 128, 4, 128, device="cuda").to(torch.float8_e4m3fn)
            scale = torch.ones(1, device="cuda")

            def call(q, ids, splits=None):
                meta, _ = get_mla_metadata()
                return flash_mla_with_kvcache(
                    q,
                    k,
                    None,
                    None,
                    128,
                    meta,
                    num_splits=splits,
                    is_fp8_kvcache=True,
                    indices=ids,
                    q_scale=scale,
                    k_scale=scale,
                    v_scale=scale,
                    p_scale=scale,
                )

            for b, s_q, expected_splits in self.CASES:
                with self.subTest(b=b, s_q=s_q, expected_splits=expected_splits):
                    q = torch.randn(b, s_q, 64, 128, device="cuda").to(torch.float8_e4m3fn)
                    ids = prefix_indices(b, s_q, 257, 2048, "cuda")

                    implicit = call(q, ids)
                    explicit = call(q, ids, torch.tensor([expected_splits], dtype=torch.int32))
                    self.assertTrue(
                        all(torch.equal(a, e) for a, e in zip(implicit, explicit))
                    )
                    for unsupported in (3, 32):
                        with self.assertRaises((RuntimeError, AssertionError, ValueError)):
                            call(q, ids, torch.tensor([unsupported], dtype=torch.int32))


if __name__ == "__main__":
    unittest.main()
