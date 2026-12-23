# SPDX-License-Identifier: Apache-2.0
"""Indexed, lazy loading of the published merged BF16/MXFP8 checkpoint."""

import json
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx


class Weights(Mapping):
    def __init__(self, directory, max_shards=3):
        self.directory = Path(directory).resolve()
        index = self.directory / "diffusion_pytorch_model.safetensors.index.json"
        self.files = json.loads(index.read_text())["weight_map"]
        if max_shards < 1:
            raise ValueError("max_shards must be positive")
        self.max_shards = max_shards
        self.shards = OrderedDict()

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __contains__(self, name):
        return name in self.files

    def __getitem__(self, name):
        path = (self.directory / self.files[name]).resolve()
        if path.parent != self.directory or path.suffix != ".safetensors":
            raise ValueError("invalid checkpoint shard")
        if path not in self.shards:
            while len(self.shards) >= self.max_shards:
                self.shards.popitem(last=False)
            self.shards[path] = mx.load(str(path))
        self.shards.move_to_end(path)
        return self.shards[path][name]


def mxfp8(x, codes, scales):
    if (
        codes.dtype != mx.uint8
        or scales.dtype != mx.uint8
        or codes.ndim != 2
        or codes.shape[1] != x.shape[-1]
        or x.shape[-1] % 32
        or scales.shape != (codes.shape[0], codes.shape[1] // 32)
    ):
        raise ValueError("expected E4M3 bytes and one E8M0 scale per 32 weights")
    shape = (*x.shape[:-1], codes.shape[0])
    # Weight-only MXFP8. Keep activations in their input precision so Metal
    # can use a tiled QMM instead of dynamically quantizing every row.
    return mx.quantized_matmul(
        x.reshape(-1, x.shape[-1]),
        codes.view(mx.uint32),
        scales,
        group_size=32,
        bits=8,
        mode="mxfp8",
    ).reshape(shape)


def linear(x, weights, prefix):
    name = prefix + ".weight"
    if name + "_codes" in weights:
        out = mxfp8(x, weights[name + "_codes"], weights[name + "_scales"])
    else:
        out = x @ weights[name].T
    bias = weights.get(prefix + ".bias")
    return out if bias is None else out + bias
