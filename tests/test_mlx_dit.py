# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic FP32 H3 forward versus a PyTorch masked AV oracle."""

import unittest

import numpy as np

try:
    import mlx.core as mx
    import torch
    import torch.nn.functional as F
except ImportError as exc:
    raise unittest.SkipTest("requires MLX and PyTorch") from exc

from sparkstreamer.mlx.transformer import SparkARTransformer


def fixture():
    rng = np.random.default_rng(83)

    def rand(*shape):
        return (rng.normal(size=shape) * 0.12).astype("f")

    w = {}

    def linear(key, n, m, bias=True):
        w[key + ".weight"] = rand(n, m)
        if bias:
            w[key + ".bias"] = rand(n)

    for key, n, m in [
        ("proj_in", 16, 8),
        ("audio_proj_in", 16, 4),
        ("context_embedder", 16, 6),
        ("time_embedder.linear_1", 16, 8),
        ("time_embedder.linear_2", 8, 16),
        ("norm_out.linear", 32, 8),
        ("proj_out", 8, 16),
        ("audio_proj_out", 4, 16),
        ("transformer_blocks.0.adaln_proj.linear", 288, 8),
    ]:
        linear(key, n, m)
    for root in ("token_refiner.refiner_blocks.0.", "transformer_blocks.0."):
        for side in "qkv":
            linear(root + "attn.to_" + side, 128, 16, False)
        for side in "qk":
            w[root + "attn.norm_" + side + ".weight"] = 1 + rand(128)
        linear(root + "attn.to_out.0", 16, 128, False)
        linear(root + "ff.net.0.proj", 48, 16, False)
        linear(root + "ff.net.2", 16, 24, False)
        for n in "12":
            w[root + "norm" + n + ".weight"] = 1 + rand(16)
    for key in ("token_refiner.final_norm", "norm_out.norm"):
        w[key + ".weight"] = 1 + rand(16)
    return w, [rand(2, 6), rand(1, 1, 8), rand(1, 2, 5, 2, 2), rand(1, 4, 4)]


def reference(weights, inputs):
    w = {k: torch.tensor(a) for k, a in weights.items()}
    prompt, anchor, video, audio = map(torch.tensor, inputs)

    def linear(x, name):
        return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))

    def norm(x, name):
        return F.rms_norm(x, (x.shape[-1],), w[name + ".weight"], eps=1e-5)

    def attention(x, root, packed=False):
        q, k, v = [linear(x, root + "attn.to_" + s) for s in "qkv"]
        q, k = norm(q, root + "attn.norm_q"), norm(k, root + "attn.norm_k")
        mask = None
        if packed:
            pos = torch.tensor(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
                + [[2, 0, 0], [3, 0, 0]] * 2
                + [[2 + t * 5 / 3, 0, 0] for t in [0, 1, 5, 9, 13]]
            )
            angle = (pos[..., None] * 10000 ** (-torch.arange(16) / 16)).flatten(1)

            def rotate(z):
                a, b, c = z.split([48, 48, 32], -1)
                return torch.cat(
                    [
                        a * angle.cos() - b * angle.sin(),
                        b * angle.cos() + a * angle.sin(),
                        c,
                    ],
                    1,
                )

            q, k = rotate(q), rotate(k)
            mask = torch.ones(12, 12, dtype=torch.bool)
            mask[:3, 3:] = False
        y = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask)[0]
        return linear(y, root + "attn.to_out.0")

    def ff(x, root):
        up, g = linear(x, root + "ff.net.0.proj").chunk(2, -1)
        return linear(up * F.silu(g), root + "ff.net.2")

    root = "token_refiner.refiner_blocks.0."
    x = linear(prompt, "context_embedder")
    x += attention(norm(x, root + "norm1"), root)
    x += ff(norm(x, root + "norm2"), root)
    x = torch.cat(
        [
            norm(x, "token_refiner.final_norm"),
            linear(anchor[0], "proj_in"),
            linear(audio[0], "audio_proj_in"),
            linear(video[0].transpose(0, 1).flatten(1), "proj_in"),
        ]
    )
    phase = torch.tensor([1.0, 1.0, 0.999] + [0.4] * 4 + [0.7] * 5)[
        :, None
    ] * 10000 ** (-torch.arange(4) / 4)
    t = F.silu(
        linear(torch.cat([phase.cos(), phase.sin()], 1), "time_embedder.linear_1")
    )
    t = F.silu(linear(t, "time_embedder.linear_2"))
    root = "transformer_blocks.0."
    m = linear(t, root + "adaln_proj.linear").view(12, 3, 96)
    a, b, g, c, d, h = m[torch.arange(12), [1, 0, 0] + [2] * 4 + [0] * 5].chunk(6, 1)
    x += g * attention(norm(x, root + "norm1") * (1 + b) + a, root, True)
    x += h * ff(norm(x, root + "norm2") * (1 + d) + c, root)
    shift, scale = linear(t, "norm_out.linear").chunk(2, 1)
    y = norm(x, "norm_out.norm") * (1 + scale) + shift
    return (
        linear(y[7:], "proj_out").reshape(1, 5, 2, 2, 2).transpose(1, 2),
        linear(y[3:7], "audio_proj_out").reshape(1, 2, 2, 4).transpose(2, 3),
    )


class TestDiT(unittest.TestCase):
    def test_parity(self):
        w, data = fixture()
        expected = reference(w, data)
        # Metal matmul has lower precision even on float32 inputs on M5.
        for device, tol in [(mx.cpu, 3e-6), (mx.gpu, 2e-3)]:
            with self.subTest(device=device), mx.stream(device):
                model = SparkARTransformer(
                    {k: mx.array(a) for k, a in w.items()},
                    {"num_layers": 1, "token_refiner_num_layers": 1},
                )
                cache = {}
                y = model(
                    *map(mx.array, data),
                    0.7,
                    0.4,
                    chunk=0,
                    cache=cache,
                    text_token_tags=mx.array([1, 0]),
                )
                self.assertFalse(cache)
                for got, target in zip(y, expected):
                    np.testing.assert_allclose(
                        np.asarray(got), target.numpy(), atol=tol, rtol=1e-5
                    )

    def test_rola_tiled_gathers(self):
        from sparkstreamer.mlx.rola import _sparse

        q, k, v = [mx.random.normal((1, 3, n, 128)) for n in (201, 977, 977)]
        full = _sparse(q, k, v, 68)
        tiled = _sparse(q, k, v, 68, gather_bytes=1)
        np.testing.assert_allclose(np.array(tiled[0]), np.array(full[0]), atol=1e-6)
        np.testing.assert_array_equal(np.array(tiled[1]), np.array(full[1]))

    def test_rola_writer(self):
        w, data = fixture()
        for role in ("rola", "rola_context"):
            base = "blocks.0.attn." + role + "."
            w[base + "proj_q.weight"] = w[base + "proj_k.weight"] = np.eye(
                128, dtype="f"
            )
            w[base + "gate_proj.weight"] = np.zeros((1, 128), dtype="f")
            w[base + "gate_bias"] = np.array([10 if role == "rola" else -10], dtype="f")
        model = SparkARTransformer(
            {k: mx.array(a) for k, a in w.items()},
            {"num_layers": 1, "token_refiner_num_layers": 1},
        )
        args = list(map(mx.array, data))
        cache = {}
        prefix = []
        for i in range(3):
            expected = model(*args, 0.7, 0.4, chunk=i, cache=cache)
            actual = model(*args, 0.7, 0.4, chunk=i, cache=cache, prefix_cache=prefix)
            for a, b in zip(expected, actual):
                np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-5)
            if i < 2:
                model(
                    *args,
                    1.0,
                    1.0,
                    chunk=i,
                    cache=cache,
                    prefix_cache=prefix,
                    write=True,
                )
        reader = model(*args, 0.7, 0.4, chunk=2, cache=cache)
        writer = model(*args, 0.7, 0.4, chunk=2, cache=cache, write=True)
        self.assertGreater(mx.max(mx.abs(reader[0] - writer[0])).item(), 1e-5)
        np.testing.assert_allclose(np.asarray(reader[1]), np.asarray(writer[1]))

    def test_history(self):
        w, data = fixture()
        model = SparkARTransformer(
            {k: mx.array(a) for k, a in w.items()},
            {
                "num_layers": 1,
                "token_refiner_num_layers": 1,
                "rola": False,
                "history_chunks": 1,
            },
        )
        args = list(map(mx.array, data))
        cache = {}
        for i in range(3):
            out = model(*args, 0.7, 0.4, chunk=i, cache=cache, write=True)
            self.assertEqual(len(cache["history"]), 1)
            if not i:
                initial = out
        self.assertGreater(mx.max(mx.abs(initial[0] - out[0])).item(), 1e-6)
        with self.assertRaises(ValueError):
            model(*args, 0.7, 0.4, chunk=2, cache=cache)
