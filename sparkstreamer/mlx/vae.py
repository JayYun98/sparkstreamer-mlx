# SPDX-License-Identifier: Apache-2.0
"""Local H3 Diffusers bundle. MLX anchor, ViT and BigVGAN; CPU audio/video encoding and tiling.

Requires torch, diffusers==0.40.0, accelerate, safetensors and Pillow.
Normalization and sampling follow sparkstreamer.serving.vae.
"""

from functools import cached_property
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch


def _cpu(x):
    return torch.from_numpy(np.array(x.astype(mx.float32), copy=True))


def _mlx(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite H3 VAE output")
    return mx.array(x.detach().float().numpy())


def _stats(model, ndim):
    shape = (1, model.config.latent_channels) + (1,) * (ndim - 2)
    return (
        mx.array(v).reshape(shape)
        for v in (model.config.latents_mean, model.config.latents_std)
    )


def _rgb_stats():
    return (
        mx.array(v).reshape(1, 3, 1, 1, 1)
        for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    )


class H3VAE:
    def __init__(self, root, *, mlx_decoder=True):
        self.root = Path(root)
        self.mlx_decoder = mlx_decoder

    @cached_property
    def video(self):
        from diffusers import AutoencoderKLMiniMaxH3

        model = AutoencoderKLMiniMaxH3.from_pretrained(
            str(self.root / "vae"),
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
        ).eval()
        if self.mlx_decoder:
            from .vae_anchor import AnchorEncoder
            from .vae_vit import VideoDecoder

            model.encoder = AnchorEncoder(model.encoder)
            model.decoder = VideoDecoder(model.decoder)
        return model

    @cached_property
    def audio(self):
        from diffusers import AutoencoderKLMiniMaxH3Audio

        return AutoencoderKLMiniMaxH3Audio.from_pretrained(
            str(self.root / "audio_vae"),
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
        ).eval()

    @cached_property
    def audio_decoder(self):
        from .vae_audio import AudioDecoder

        return AudioDecoder(self.audio)

    @property
    def sampling_rate(self):
        return self.audio.config.sampling_rate

    @torch.inference_mode()
    def encode_audio(self, waveform):
        """[B,1,S] mono (stereo as B=2) -> [B,32,ceil(S/800)]."""
        posterior = self.audio.encode(_cpu(waveform), return_dict=False)[0]
        mean, std = _stats(self.audio, 3)
        return ((_mlx(posterior.mode()) - mean) / std).astype(mx.bfloat16)

    @torch.inference_mode()
    def decode_audio(self, z):
        if z.ndim != 3 or z.shape[1] != 32:
            raise ValueError("Expected [B,32,T] audio latent")
        mean, std = _stats(self.audio, 3)
        latent = z.astype(mx.float32) * std + mean
        if self.mlx_decoder:
            y = self.audio_decoder(latent)
            if not mx.all(mx.isfinite(y)).item():
                raise FloatingPointError("Nonfinite audio")
            return y
        return _mlx(self.audio.decode(_cpu(latent), return_dict=False)[0])

    @torch.inference_mode()
    def encode_video(self, pixels, *, seed=42):
        """RGB [B,3,T,H,W] in [0,1] -> normalized [B,24,t,h,w]."""
        if (
            pixels.ndim != 5
            or pixels.shape[1] != 3
            or any(n % 16 for n in pixels.shape[-2:])
        ):
            raise ValueError("Expected [B,3,T,H,W] RGB with H,W multiples of 16")
        mean, std = _rgb_stats()
        posterior = self.video.encode(_cpu((pixels - mean) / std), return_dict=False)[0]
        z = posterior.sample(generator=torch.Generator().manual_seed(seed)).half()
        mean, std = _stats(self.video, 5)
        return ((_mlx(z) - mean) / std).astype(mx.bfloat16)

    def encode_image(self, image, *, height, width, seed=42):
        """PIL anchor -> [1,N,96] rows ordered as in minimax_h3.layout.patchify_video."""
        if image.size != (width, height) or height % 32 or width % 32:
            raise ValueError(
                "Anchor must match requested size, both dimensions multiples of 32"
            )
        rgb = mx.array(np.asarray(image.convert("RGB"))).transpose(2, 0, 1)
        z = self.encode_video(rgb[None, :, None] / 255.0, seed=seed)
        b, c, t, h, w = z.shape
        return (
            z.reshape(b, c, t, h // 2, 2, w // 2, 2)
            .transpose(0, 2, 3, 5, 1, 4, 6)
            .reshape(b, -1, c * 4)
        )

    @torch.inference_mode()
    def _decode(self, z):
        """[B,24,t,h,w] -> raw decoder values, before blending and clipping."""
        if z.ndim != 5 or z.shape[1] != 24 or z.shape[2] < 3:
            raise ValueError(
                "Expected [B,24,t,h,w] video latent with at least 3 temporal tokens"
            )
        mean, std = _stats(self.video, 5)
        pixels = _mlx(self.video.decode(_cpu(z * std + mean), return_dict=False)[0])
        return pixels

    @staticmethod
    def _rgb(pixels):
        mean, std = _rgb_stats()
        return mx.clip(pixels * std + mean, 0.0, 1.0)

    def decode_video(self, z):
        return self._rgb(self._decode(z))

    def decode_window(self, clip, overlap=None):
        """Decode seven tokens. Emit 17 frames (22 on flush); pass raw tail to the next call."""
        if clip.shape[2] != 7:
            raise ValueError(
                "Each H3 window requires five new tokens and two lookahead tokens"
            )
        pixels = self._decode(clip)
        tail = mx.contiguous(pixels[:, :, -5:])
        if overlap is not None:
            if overlap.shape != tail.shape:
                raise ValueError("Video geometry changed within a stream")
            weight = mx.arange(5).reshape(1, 1, 5, 1, 1) / 5.0
            start = overlap * (1 - weight) + pixels[:, :, :5] * weight
            pixels = mx.concatenate([start, pixels[:, :, 5:]], axis=2)
        return self._rgb(pixels), tail
