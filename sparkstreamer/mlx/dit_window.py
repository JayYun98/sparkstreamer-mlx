# SPDX-License-Identifier: Apache-2.0 AND MIT
# Adapted from Alibaba SparkStreamer (2026), SolarWM (2026) and PRoPE (see NOTICE).
"""Chunk-causal AV window geometry. Only position metadata is built on CPU."""

import mlx.core as mx
import numpy as np

from .rola import RoLA, _position


def _camera(views):
    radius = np.linalg.norm(views[:, :3, 3:], axis=1, keepdims=True)
    views[:, :3, 3:] *= np.log1p(radius) / (4 * np.maximum(radius, 1e-30))
    projection = (
        np.diag([969.6969696969696 / 1920, 969.6969696969696 / 1080, 1, 1]) @ views
    )
    return tuple(
        mx.array(a[None].astype("f"))
        for a in (projection.transpose(0, 2, 1), np.linalg.inv(projection), projection)
    )


class Window:
    def __init__(
        self, nt, h, w, chunk, history, na, views, theta, trim=True, prefix_cache=None
    ):
        self.prefix_cache = prefix_cache
        self.reuse = bool(prefix_cache)
        frame = h * w // 4
        self.cond, self.audio = nt + frame, na
        self.previous = history
        first = chunk - len(history)
        area = np.sqrt(h * w)

        def axis(n):
            return (np.arange(0, n, 2) / area + (1 - n / area) / 2) * 32

        y, x = np.meshgrid(axis(h), axis(w), indexing="ij")
        count = (len(history) + 1) * 5
        times = nt + np.cumsum([0] + ([1, 4, 4, 4, 4] * count)[: count - 1]) * (5 / 3)
        video = np.stack(
            [times.repeat(frame), np.tile(y.ravel(), count), np.tile(x.ravel(), count)],
            -1,
        )
        text = np.zeros((nt, 3))
        text[:, 0] = np.arange(nt)
        start = history[-1]["end"] if history else 0
        self.end = start + na // 2
        audio = []
        self.keep = []
        for i, entry in enumerate([*history, {"end": self.end, "rows": na}]):
            n = entry["rows"] // 2
            ids = np.arange(entry["end"] - n, entry["end"])
            indices = np.arange(n)
            if trim and first and i == 0 and history:
                indices = indices[ids >= (85 * first + 2) // 3]
            self.keep.append(mx.array(np.r_[indices, indices + n].astype("i")))
            pos = np.zeros((2 * len(indices), 3))
            pos[:, 0] = nt + np.tile(ids[indices], 2) - 85 * first / 3
            pos[:, 2] = np.repeat([x.flat[0], x.flat[-1]], len(indices))
            audio.append(pos)
        self.prefix = self.cond + sum(map(len, audio))
        pos = np.concatenate([text, video[:frame], *audio, video])
        phase = (pos[:, :, None] * theta ** (-np.arange(16) / 16)).reshape(len(pos), 48)
        phase = mx.array(np.tile(phase, (1, 2)).astype("f"))
        self.rotary = mx.cos(phase), mx.sin(phase)
        self.qrows = mx.array(
            np.r_[
                : self.cond,
                self.prefix - na : self.prefix,
                self.prefix + len(video) - 5 * frame : len(pos),
            ].astype("i")
        )
        if self.reuse:
            self.qrows = self.qrows[self.cond :]
        cameras = np.tile(np.eye(4), (len(pos), 1, 1))
        if views is not None:
            views = np.asarray(views.astype(mx.float32)).reshape(-1, 4, 4)
            cameras[nt : self.cond] = views[0]
            cameras[self.prefix :] = views[1 + 5 * first : 1 + 5 * (chunk + 1)].repeat(
                frame, 0
            )
        self.qmat, self.kmat, self.omat = _camera(cameras)

    def attend(self, q, k, v, layer, staged, rola):
        c, p = self.cond, self.cond + self.audio
        if self.reuse:
            pk, pv = self.prefix_cache[layer]
            k = mx.concatenate([pk, k], 2)
            v = mx.concatenate([pv, v], 2)
        elif self.prefix_cache is not None:
            # Do not retain the entire first chunk via a strided slice.
            self.prefix_cache.append(
                (mx.contiguous(k[:, :, :c]), mx.contiguous(v[:, :, :c]))
            )
            mx.eval(self.prefix_cache[-1])
        if staged is not None:
            staged.append((k[:, :, c:], v[:, :, c:]))

        def visible(current, slot):
            old = [entry["layers"][layer][slot] for entry in self.previous]
            return mx.concatenate(
                [
                    current[:, :, :c],
                    *(a[:, :, idx] for a, idx in zip(old, self.keep)),
                    current[:, :, c:p],
                    *(a[:, :, entry["rows"] :] for a, entry in zip(old, self.previous)),
                    current[:, :, p:],
                ],
                2,
            )

        k, v = visible(k, 0), visible(v, 1)
        qr = tuple(a[self.qrows] for a in self.rotary)
        qm, om = self.qmat[:, self.qrows], self.omat[:, self.qrows]
        dtype = q.dtype
        query = _position(q, qr, qm).astype(dtype)
        key = _position(k, self.rotary, self.kmat).astype(dtype)
        val = _position(v, None, self.kmat).astype(dtype)
        sdpa = mx.fast.scaled_dot_product_attention
        scale = q.shape[-1] ** -0.5
        outputs = []
        if self.reuse:
            c, p = 0, self.audio
        else:
            outputs.append(
                sdpa(query[:, :, :c], key[:, :, :c], val[:, :, :c], scale=scale)
            )
        stop = p if rola else q.shape[2]
        if stop > c:
            outputs.append(sdpa(query[:, :, c:stop], key, val, scale=scale))
        dense = _position(mx.concatenate(outputs, 2), None, om[:, :stop]).astype(dtype)
        if not rola:
            return dense
        op = RoLA(rola)
        kv = op.append(
            k.astype(mx.float32),
            v.astype(mx.float32),
            rotary=self.rotary,
            matrix=self.kmat,
        )
        result, _ = op(
            q[:, :, p:].astype(mx.float32),
            kv,
            self.prefix,
            rotary=tuple(a[p:] for a in qr),
            matrix=qm[:, p:],
            output_matrix=om[:, p:],
        )
        return mx.concatenate([dense, result.astype(dtype)], 2)
