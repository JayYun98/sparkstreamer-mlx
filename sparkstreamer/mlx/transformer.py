# SPDX-License-Identifier: Apache-2.0
# Adapted for MLX from Alibaba SparkStreamer (2026) and vLLM-Omni contributors
# (minimax_h3_transformer.py, 639abb2a9). Uses merged Diffusers key order.
"""Single-rollout H3 AV DiT. Commit a clean forward once per completed chunk."""

import math

import mlx.core as mx

from .dit_window import Window


def patchify_video(latents):
    b, c, t, h, w = latents.shape
    return (
        latents.reshape(b, c, t, h // 2, 2, w // 2, 2)
        .transpose(0, 2, 3, 5, 1, 4, 6)
        .reshape(b, -1, c * 4)
    )


def unpatchify_video(rows, frames, height, width):
    return (
        rows.reshape(rows.shape[0], frames, height // 2, width // 2, -1, 2, 2)
        .transpose(0, 4, 1, 2, 5, 3, 6)
        .reshape(rows.shape[0], -1, frames, height, width)
    )


def _silu(x):
    return x * mx.sigmoid(x)


class SparkARTransformer:
    def __init__(self, weights, config=None, *, linear=None):
        self.w = weights
        self.modulations = {}
        self.cfg = config or {}
        self.layers = self.cfg.get("num_layers", 50)
        self.history = self.cfg.get("history_chunks", 5)
        self.dtype = weights["context_embedder.weight"].dtype
        if linear is None:
            from .weights import linear as project

            self.linear = lambda name, x: project(x, weights, name)
        else:
            self.linear = linear

    def _norm(self, name, x, eps="norm_eps"):
        return mx.fast.rms_norm(x, self.w[name + ".weight"], self.cfg.get(eps, 1e-5))

    def _attention(self, name, x, window=None, layer=None, staged=None, rola=None):
        def project(side):
            a = self.linear(name + ".to_" + side, x).reshape(x.shape[0], -1, 128)
            if side != "v":
                a = self._norm(name + ".norm_" + side, a, "qk_norm_eps")
            return a.transpose(1, 0, 2)[None]

        q, k, v = (project(side) for side in "qkv")
        if window is None:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5)
        else:
            out = window.attend(q, k, v, layer, staged, rola)
        return self.linear(
            name + ".to_out.0", out[0].transpose(1, 0, 2).reshape(x.shape[0], -1)
        )

    def _ff(self, name, x):
        up, gate = mx.split(self.linear(name + ".ff.net.0.proj", x), 2, axis=-1)
        return self.linear(name + ".ff.net.2", up * _silu(gate))

    def refine_prompt(self, prompt):
        x = self.linear("context_embedder", prompt.astype(self.dtype))
        for i in range(self.cfg.get("token_refiner_num_layers", 2)):
            name = f"token_refiner.refiner_blocks.{i}"
            x = x + self._attention(name + ".attn", self._norm(name + ".norm1", x))
            x = x + self._ff(name, self._norm(name + ".norm2", x))
        return self._norm("token_refiner.final_norm", x)

    def _time(self, times):
        n = self.w["time_embedder.linear_1.weight"].shape[1] // 2
        phase = times[:, None] * mx.exp(-math.log(10000) * mx.arange(n) / n)
        freq = mx.concatenate([mx.cos(phase), mx.sin(phase)], -1)
        hidden = _silu(self.linear("time_embedder.linear_1", freq))
        return _silu(self.linear("time_embedder.linear_2", hidden)).astype(self.dtype)

    def prepare_modulations(self, steps, keyframe_timestep=0.999):
        """Materialize only the small modulation tables for the fixed sampler."""
        rows = [(1.0, keyframe_timestep, float(a), float(v)) for v, a in steps]
        if not rows:
            raise ValueError("expected at least one timestep")
        embeddings = [self._time(mx.array(row, mx.float32)) for row in rows]
        tables = []
        for layer in range(self.layers):
            name = f"transformer_blocks.{layer}.adaln_proj.linear"
            # Keep the four-row BF16 matmul shape identical to uncached evaluation.
            table = mx.stack(
                [self.linear(name, emb).reshape(12, 6, -1) for emb in embeddings]
            )
            mx.eval(table)
            tables.append(table)
        self.modulations = {
            row: [table[i] for table in tables] for i, row in enumerate(rows)
        }

    def _rola(self, layer, chunk, write):
        if chunk < self.cfg.get("dense_chunks", 2) or not self.cfg.get("rola", True):
            return None
        name = f"blocks.{layer}.attn.rola"
        if write and name + "_context.gate_bias" in self.w:
            name += "_context"
        keys = ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")
        return {k: self.w[name + "." + k].astype(mx.float32) for k in keys}

    def predict_video(
        self,
        prompt,
        anchor_rows,
        current_latents,
        audio_rows,
        video_t,
        audio_t,
        *,
        chunk,
        cache,
        write=False,
        return_audio=True,
        text_token_tags=None,
        viewmats=None,
        keyframe_timestep=0.999,
        prefix_cache=None,
    ):
        """cache={} at chunk zero. Raw K/V are re-positioned as the window slides."""
        b, channels, frames, h, w = current_latents.shape
        if (
            b != 1
            or frames != 5
            or h % 2
            or w % 2
            or anchor_rows.shape != (1, h * w // 4, channels * 4)
        ):
            raise ValueError("expected one five-frame chunk and one patchified anchor")
        if chunk != cache.get("next", 0):
            raise ValueError("chunk must follow the last committed chunk")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        if (
            prompt.ndim != 2
            or audio_rows.ndim != 3
            or audio_rows.shape[0] != 1
            or audio_rows.shape[1] % 2
        ):
            raise ValueError("expected text rows and [1,2*T,Ca] stereo audio")
        nt, na = prompt.shape[0], audio_rows.shape[1]
        history = cache.get("history", [])
        window = Window(
            nt,
            h,
            w,
            chunk,
            history,
            na,
            viewmats,
            self.cfg.get("rope_theta", 10000.0),
            self.cfg.get("audio_window_rule") != "none",
            prefix_cache,
        )
        video = patchify_video(current_latents)
        if not window.reuse:
            video = mx.concatenate([anchor_rows, video], 1)
        video = video[0]
        video = self.linear("proj_in", video.astype(mx.float32)).astype(self.dtype)
        audio = self.linear("audio_proj_in", audio_rows[0].astype(mx.float32)).astype(
            self.dtype
        )
        nf = h * w // 4
        if window.reuse:
            x = mx.concatenate([audio, video])
        else:
            prefix = [self.refine_prompt(prompt)] if nt else []
            x = mx.concatenate([*prefix, video[:nf], audio, video[nf:]])
        times = mx.stack(
            [
                mx.array(t, mx.float32).reshape(())
                for t in (1.0, keyframe_timestep, audio_t, video_t)
            ]
        )
        emb = self._time(times)
        tags = (
            mx.ones(nt, mx.int32)
            if text_token_tags is None
            else text_token_tags.reshape(nt).astype(mx.int32)
        )
        index = mx.concatenate(
            [tags, mx.full(nf, 3), mx.full(na, 8), mx.full(5 * nf, 9)]
        )
        if window.reuse:
            index = index[nt + nf :]
        cached = None
        if self.modulations:
            cached = self.modulations.get(
                (1.0, keyframe_timestep, float(audio_t), float(video_t))
            )
        staged = [] if write else None
        for layer in range(self.layers):
            name = f"transformer_blocks.{layer}"
            mod = (
                cached[layer]
                if cached is not None
                else self.linear(name + ".adaln_proj.linear", emb).reshape(
                    12, 6, x.shape[-1]
                )
            )
            for branch in range(2):
                j = 3 * branch
                norm = self._norm(name + f".norm{branch + 1}", x)
                z = norm * (1 + mod[index, j + 1]) + mod[index, j]
                if branch == 0:
                    z = self._attention(
                        name + ".attn",
                        z,
                        window,
                        layer,
                        staged,
                        self._rola(layer, chunk, write),
                    )
                else:
                    z = self._ff(name, z)
                x = x + mod[index, j + 2] * z
            if self.cfg.get("eval_layers", True):
                mx.eval(x)
        shift, scale = mx.split(self.linear("norm_out.linear", emb[2:]), 2, axis=-1)
        out = self._norm("norm_out.norm", x[-(na + 5 * nf) :], "final_norm_eps")

        def head(name, rows, i):
            return self.linear(
                name, (rows * (1 + scale[i]) + shift[i]).astype(mx.float32)
            )

        video = unpatchify_video(head("proj_out", out[na:], 1)[None], frames, h, w)
        audio = head("audio_proj_out", out[:na], 0).reshape(
            1, 2, na // 2, audio_rows.shape[-1]
        )
        if write:
            mx.eval(video, audio, staged)
            entry = {"rows": na, "end": window.end, "layers": staged}
            cache.update(next=chunk + 1, history=(history + [entry])[-self.history :])
        return (video, audio.swapaxes(2, 3)) if return_audio else video

    __call__ = predict_video
