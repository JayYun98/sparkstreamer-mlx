# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
    import torch
except ImportError as exc:
    raise unittest.SkipTest("MLX and torch required") from exc

from sparkstreamer.mlx.weights import Weights, linear, mxfp8


class PackedTest(unittest.TestCase):
    def test_bad_layout(self):
        with self.assertRaises(ValueError):
            mxfp8(
                mx.ones((1, 64)),
                mx.zeros((32, 64), mx.uint8),
                mx.zeros((32, 1), mx.uint8),
            )

    @unittest.skipUnless(os.getenv("H3_MERGED"), "local merged H3 transformer required")
    def test_real_projection(self):
        weights = Weights(Path(os.environ["H3_MERGED"]))
        prefix = "transformer_blocks.0.attn.to_q"
        codes = weights[prefix + ".weight_codes"]
        scales = weights[prefix + ".weight_scales"]

        x = mx.array(
            np.random.default_rng(44).normal(size=(4, codes.shape[1])).astype("f")
        )
        y = linear(x, weights, prefix)
        self.assertEqual(y.shape, (4, 7168))
        self.assertTrue(mx.isfinite(y).all().item())
        idx = mx.arange(0, 7168, 97)
        rows = torch.tensor(np.array(codes[idx])).view(torch.float8_e4m3fn).float()
        factors = torch.exp2(torch.tensor(np.array(scales[idx])).float() - 127)
        decoded = (rows.reshape(len(idx), -1, 32) * factors[..., None]).flatten(1)
        expected = torch.tensor(np.array(x)) @ decoded.T
        np.testing.assert_allclose(
            np.array(y[:, idx]), expected.numpy(), rtol=2e-4, atol=2e-4
        )

    @unittest.skipUnless(os.getenv("H3_MERGED"), "local merged H3 transformer required")
    def test_fixed_schedule_cache(self):
        from sparkstreamer.mlx.transformer import SparkARTransformer

        model = SparkARTransformer(Weights(os.environ["H3_MERGED"]), {"num_layers": 1})
        mx.random.seed(62)
        params = [
            mx.zeros((0, 5120)),
            mx.zeros((1, 4, 96)),
            mx.random.normal((1, 24, 5, 4, 4)),
            mx.random.normal((1, 32, 32)),
            0.75,
            0.5,
        ]
        reference = model.predict_video(*params, chunk=0, cache={})
        model.prepare_modulations([(0.75, 0.5), (1.0, 1.0)])
        out = model.predict_video(*params, chunk=0, cache={})
        for x, y in zip(reference, out):
            np.testing.assert_array_equal(np.array(x), np.array(y))
