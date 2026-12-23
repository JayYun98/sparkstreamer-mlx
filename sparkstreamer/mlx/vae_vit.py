# SPDX-License-Identifier: Apache-2.0
"""MLX implementation of Diffusers' MiniMaxH3VideoViTDecoder3d (Apache-2.0)."""

import math

import mlx.core as mx
import numpy as np
import torch


class VideoDecoder(torch.nn.Module):
    """Preserve the Diffusers CPU tile interface, run each complete ViT tile on Metal."""

    def __init__(self, decoder, dtype=mx.float32):
        super().__init__()
        # Diffusers queries the decoder input dtype before calling forward.
        self.register_buffer(
            "input_dtype", torch.empty(0, dtype=torch.float32), persistent=False
        )
        self.layers = len(decoder.transformer_blocks)
        block = decoder.transformer_blocks[0]
        self.heads = block.attn.heads
        self.eps = block.norm1.eps
        self.patch = decoder.patch_size
        self.time_patch = decoder.patch_size_t
        self.freq = mx.array(decoder.rope.inv_freq.float().cpu().numpy())
        self.weights = {}
        for name, value in decoder.named_parameters():
            self.weights[name] = mx.array(value.detach().float().cpu().numpy()).astype(
                dtype
            )
        self.dtype = dtype

    def _angles(self, shape, suffix):
        axes = [2 * (mx.arange(n) + 0.5) / n - 1 for n in shape]
        coords = mx.stack(mx.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        coords = mx.pad(coords, [(0, suffix), (0, 0)])
        theta = (2 * math.pi * coords[..., None] * self.freq).reshape(
            -1, 3 * self.freq.size
        )
        return mx.cos(theta).astype(self.dtype), mx.sin(theta).astype(self.dtype)

    def _rotate(self, x, cos, sin):
        x = mx.fast.rms_norm(x, None, self.eps)
        a, b, rest = mx.split(x, [cos.shape[-1], 2 * cos.shape[-1]], axis=-1)
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin, rest], axis=-1)

    def _linear(self, x, key):
        return mx.addmm(self.weights[key + ".bias"], x, self.weights[key + ".weight"].T)

    def decode(self, z):
        b, c, t, h, w = z.shape
        n = t * h * w
        x = self._linear(
            z.transpose(0, 2, 3, 4, 1).reshape(b, n, c).astype(self.dtype), "proj_in"
        )
        regs = self.weights["register_tokens"]
        x = mx.concatenate(
            [x, mx.broadcast_to(regs, (b, *regs.shape[1:])), mx.zeros_like(x[:, :1])],
            axis=1,
        )
        angles = self._angles((t, h, w), regs.shape[1] + 1)
        for i in range(self.layers):
            key = f"transformer_blocks.{i}."
            y = mx.fast.rms_norm(x, self.weights[key + "norm1.weight"], self.eps)
            q, k, v = [
                self._linear(y, key + "attn.to_" + name)
                .reshape(b, x.shape[1], self.heads, -1)
                .transpose(0, 2, 1, 3)
                for name in "qkv"
            ]
            out = mx.fast.scaled_dot_product_attention(
                self._rotate(q, *angles),
                self._rotate(k, *angles),
                v,
                scale=q.shape[-1] ** -0.5,
            )
            out = out.transpose(0, 2, 1, 3).reshape(x.shape)
            x = (
                x
                + self._linear(out, key + "attn.to_out.0")
                * self.weights[key + "scale1"]
            )
            y = mx.fast.rms_norm(x, self.weights[key + "norm2.weight"], self.eps)
            a, gate = mx.split(self._linear(y, key + "ff.net.0.proj"), 2, axis=-1)
            x = (
                x
                + self._linear(a * (gate * mx.sigmoid(gate)), key + "ff.net.2")
                * self.weights[key + "scale2"]
            )
        x = mx.fast.layer_norm(
            x[:, :n],
            self.weights["norm_out.weight"],
            self.weights["norm_out.bias"],
            self.eps,
        )
        p, pt = self.patch, self.time_patch
        pixels = self._linear(x, "proj_out").reshape(b, t, h, w, -1, pt, p, p)
        return pixels.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(
            b, -1, t * pt, h * p, w * p
        )

    def forward(self, z):
        pixels = self.decode(mx.array(z.detach().float().cpu().numpy()))
        return torch.from_numpy(np.array(pixels.astype(mx.float32), copy=True))
