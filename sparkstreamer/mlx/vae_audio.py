# SPDX-License-Identifier: Apache-2.0
"""MLX inference for the H3 BigVGAN decoder, adapted from Diffusers (Apache-2.0)."""

import mlx.core as mx
import torch


def _array(tensor):
    return mx.array(tensor.detach().float().cpu().numpy())


def _conv(layer):
    if hasattr(layer, "weight_g"):
        # The legacy Torch pre-hook only refreshes .weight on forward.
        torch.nn.utils.remove_weight_norm(layer)
    transpose = isinstance(layer, torch.nn.ConvTranspose1d)
    fn = mx.conv_transpose1d if transpose else mx.conv1d
    weight = _array(layer.weight).transpose((1, 2, 0) if transpose else (0, 2, 1))
    bias = _array(layer.bias) if layer.bias is not None else 0
    stride, pad, dilation = layer.stride[0], layer.padding[0], layer.dilation[0]
    return lambda x: fn(x, weight, stride=stride, padding=pad, dilation=dilation) + bias


def _activation(layer):
    up, down = layer.upsample, layer.downsample.lowpass
    low = _array(down.filter).transpose(0, 2, 1)
    high = _array(up.filter).transpose(0, 2, 1)
    alpha, beta = mx.exp(_array(layer.act.alpha)), mx.exp(_array(layer.act.beta))

    def apply(x):
        b, t, c = x.shape
        # Fold channels into batch for independent one-channel anti-aliasing filters.
        x = x.transpose(0, 2, 1).reshape(b * c, t, 1)
        x = mx.pad(x, [(0, 0), (up.pad, up.pad), (0, 0)], mode="edge")
        x = up.ratio * mx.conv_transpose1d(x, high, stride=up.stride)
        x = x[:, up.pad_left : -up.pad_right].reshape(b, c, -1)
        x = x + mx.square(mx.sin(alpha[:, None] * x)) / (beta[:, None] + 1e-9)
        x = mx.pad(
            x.reshape(b * c, -1, 1),
            [(0, 0), (down.pad_left, down.pad_right), (0, 0)],
            mode="edge",
        )
        return mx.conv1d(x, low, stride=down.stride).reshape(b, c, t).transpose(0, 2, 1)

    return apply


def _block(block):
    layers = [
        (
            _activation(block.activations[2 * i]),
            _conv(a),
            _activation(block.activations[2 * i + 1]),
            _conv(b),
        )
        for i, (a, b) in enumerate(zip(block.convs1, block.convs2))
    ]

    def apply(x):
        for act1, conv1, act2, conv2 in layers:
            x = x + conv2(act2(conv1(act1(x))))
        return x

    return apply


class AudioDecoder:
    def __init__(self, model):
        self.proj = _conv(model.dec_in_proj)
        dec = model.decoder
        self.pre = _conv(dec.conv_pre)
        n = dec.num_kernels
        self.stages = [
            (_conv(up[0]), [_block(dec.resblocks[i * n + j]) for j in range(n)])
            for i, up in enumerate(dec.ups)
        ]
        self.act = _activation(dec.activation_post)
        self.post = _conv(dec.conv_post)

    def __call__(self, z):
        x = self.pre(self.proj(z.transpose(0, 2, 1)))
        for up, blocks in self.stages:
            x = up(x)
            x = sum(block(x) for block in blocks) / len(blocks)
            mx.eval(x)
        return mx.clip(self.post(self.act(x)), -1.0, 1.0).transpose(0, 2, 1)
