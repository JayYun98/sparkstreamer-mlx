# SPDX-License-Identifier: Apache-2.0
"""Set H3_VAE_ROOT to run the additional local checkpoint tests."""

import os
import tempfile
import unittest
from importlib.util import find_spec

if not all(find_spec(pkg) for pkg in ("mlx", "diffusers", "torch", "PIL")):
    raise unittest.SkipTest("Requires MLX and H3 Diffusers dependencies")

import mlx.core as mx
import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
    MiniMaxH3VideoViTDecoder3d,
)
from PIL import Image

from sparkstreamer.mlx.vae import H3VAE
from sparkstreamer.mlx.vae_vit import VideoDecoder


class TestH3VAE(unittest.TestCase):
    @torch.inference_mode()
    def test_metal_matches_diffusers(self):
        torch.manual_seed(12)
        model = MiniMaxH3VideoViTDecoder3d(
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=64,
            patch_size=2,
            patch_size_t=4,
        ).eval()
        for layer in model.transformer_blocks:
            layer.scale1.fill_(0.6)
            layer.scale2.fill_(0.8)
        z = torch.randn(2, 24, 7, 3, 4)
        # M5 defaults to TF32 matmul. Run with MLX_ENABLE_TF32=0 for strict parity.
        tol = 1e-5 if os.getenv("MLX_ENABLE_TF32") == "0" else 0.004
        torch.testing.assert_close(
            VideoDecoder(model)(z), model(z), atol=tol, rtol=1e-5
        )

    def test_stream_matches_batch(self):
        from diffusers import AutoencoderKLMiniMaxH3

        with tempfile.TemporaryDirectory() as root:
            model = AutoencoderKLMiniMaxH3(
                block_out_channels=(8,) * 6,
                norm_num_groups=4,
                decoder_num_layers=1,
                decoder_num_attention_heads=2,
            )
            model.save_pretrained(os.path.join(root, "vae"))
            vae = H3VAE(root)
            pixels = torch.randn(1, 3, 1, 64, 64)
            with torch.inference_mode():
                encoded = vae.video.encoder(pixels)
                expected = model.encoder(pixels)
                tol = 1e-4 if os.getenv("MLX_ENABLE_TF32") == "0" else 0.03
                torch.testing.assert_close(encoded, expected, atol=tol, rtol=1e-4)
            self.assertEqual(
                vae.encode_image(Image.new("RGB", (64, 64)), height=64, width=64).shape,
                (1, 4, 96),
            )
            z = mx.random.normal((1, 24, 12, 2, 2))
            first, overlap = vae.decode_window(z[:, :, :7])
            last, _ = vae.decode_window(z[:, :, 5:], overlap)
            actual = mx.concatenate([first[:, :, :17], last], axis=2)
            np.testing.assert_allclose(
                np.asarray(actual), np.asarray(vae.decode_video(z)), atol=1e-6
            )

    @unittest.skipUnless(os.getenv("H3_VAE_ROOT"), "Local H3 weights required")
    def test_audio(self):
        vae = H3VAE(os.environ["H3_VAE_ROOT"])
        z = vae.encode_audio(mx.zeros((2, 1, 3199)))
        self.assertEqual(z.shape, (2, 32, 4))
        y = vae.decode_audio(z)
        self.assertEqual(y.shape, (2, 1, 3200))
        self.assertEqual(vae.sampling_rate, 32000)
        self.assertLessEqual(mx.max(mx.abs(y)).item(), 1.0)
        # Long streams discard old history. Check the retained 64 latent
        # tokens are sufficient before the first published sample.
        signal = mx.random.normal((1, 32, 105), key=mx.random.key(12))
        full = vae.decode_audio(signal)
        tail = vae.decode_audio(signal[..., 15:])
        np.testing.assert_allclose(
            np.asarray(full[..., 79 * 800 :]),
            np.asarray(tail[..., 64 * 800 :]),
            atol=1e-4,
        )
        vae.mlx_decoder = False
        expected = vae.decode_audio(z)
        np.testing.assert_allclose(np.asarray(y), np.asarray(expected), atol=1e-4)

    @unittest.skipUnless(os.getenv("H3_VAE_ROOT"), "Local H3 weights required")
    def test_video(self):
        vae = H3VAE(os.environ["H3_VAE_ROOT"])
        image = Image.new("RGB", (64, 64), (128, 64, 192))
        rows = vae.encode_image(image, height=64, width=64)
        self.assertEqual(rows.shape, (1, 4, 96))
        z = (
            rows.reshape(1, 2, 2, 24, 2, 2)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(1, 24, 1, 4, 4)
        )
        rgb = vae.decode_video(mx.repeat(z, 7, axis=2))
        self.assertEqual(rgb.shape, (1, 3, 22, 64, 64))
        self.assertTrue(np.isfinite(np.asarray(rgb)).all())
