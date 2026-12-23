# SPDX-License-Identifier: Apache-2.0
"""Single-frame specialization of Diffusers' MiniMaxH3VideoEncoder3d (Apache-2.0)."""

import mlx.core as mx
import numpy as np
import torch


class AnchorEncoder(torch.nn.Module):
    """Causal zero padding leaves only the final temporal kernel slice for a still."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.kernels = {}

    def _conv(self, x, layer):
        if layer not in self.kernels:
            w = layer.weight.detach()[:, :, -1].permute(0, 2, 3, 1).contiguous()
            self.kernels[layer] = (
                mx.array(w.numpy()),
                mx.array(layer.bias.detach().numpy()),
            )
        w, bias = self.kernels[layer]
        p = layer.spatial_padding
        if p:
            x = mx.pad(x, [(0, 0), (p, p), (p, p), (0, 0)], mode="reflect")
        return mx.conv2d(x, w, stride=layer.stride[-2:]) + bias

    @staticmethod
    def _activate(x, norm):
        groups = x.reshape(*x.shape[:3], norm.num_groups, -1)
        centered = groups - groups.mean((1, 2, 4), keepdims=True)
        inv = mx.rsqrt(mx.square(centered).mean((1, 2, 4), keepdims=True) + norm.eps)
        y = (centered * inv).reshape(x.shape)
        y = y * mx.array(norm.weight.detach().numpy()) + mx.array(
            norm.bias.detach().numpy()
        )
        return y * mx.sigmoid(y)

    def forward(self, pixels):
        if pixels.shape[2] != 1:
            return self.encoder(pixels)
        enc = self.encoder
        x = self._conv(
            mx.array(pixels.detach().numpy())[:, :, 0].transpose(0, 2, 3, 1),
            enc.conv_in,
        )
        for block in enc.down_blocks:
            for layer in block.resnets:
                skip = self._conv(x, layer.conv_shortcut) if layer.conv_shortcut else x
                x = self._conv(self._activate(x, layer.norm1), layer.conv1)
                x = self._conv(self._activate(x, layer.norm2), layer.conv2) + skip
            for down in block.downsamplers or ():
                if down.spatial_stride == 2:
                    x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)], mode="reflect")
                x = self._conv(x, down.conv)
        x = self._conv(self._activate(x, enc.norm_out), enc.conv_out)
        return torch.from_numpy(
            np.array(x.transpose(0, 3, 1, 2)[:, :, None], copy=True)
        )
