# SPDX-License-Identifier: Apache-2.0 AND MIT
# PRoPE transforms: Copyright (c) the PRoPE authors; see NOTICE.
# Adapted from Alibaba SparkStreamer serving/rola.py (Copyright 2026 Alibaba Group).
# Changes: MLX block gathers, incremental history summary and positional inputs.
"""FP32 inference for H3 B,H,S,128 tensors. All current queries correspond to the KV suffix."""
from dataclasses import dataclass
from math import ceil
import mlx.core as mx


@dataclass(frozen=True)
class History:
    key: mx.array
    value: mx.array
    summary: mx.array


def _position(a, rotary, matrix):
    if rotary is not None:
        cos, sin = rotary
        if cos.shape != sin.shape or cos.shape != (a.shape[2], 96):
            raise ValueError("expected [rows,96] H3 rotary tables")
        rotated = mx.concatenate([-a[..., 48:96], a[..., :48]], -1)
        a = mx.concatenate([a[..., :96]*cos + rotated*sin, a[..., 96:]], -1)
    if matrix is None:
        return a
    if matrix.shape != (a.shape[0], a.shape[2], 4, 4):
        raise ValueError("expected per-row camera matrices [batch,rows,4,4]")
    suffix = a[..., 96:].reshape(*a.shape[:-1], 8, 4)
    suffix = suffix @ matrix[:, None].swapaxes(-1, -2)
    return mx.concatenate([a[..., :96], suffix.flatten(-2)], -1)


def _blocks(a):
    n = a.shape[2]
    if n % 64:
        a = mx.pad(a, [(0,0),(0,0),(0,(-n)%64),(0,0)])
    return a.reshape(*a.shape[:2], -1, 64, 128)


def _pool(blocks, n):
    count = mx.clip(n - mx.arange(blocks.shape[2])*64, 1, 64)
    return blocks.sum(3) / count[:, None]


def _sparse(q, k, v, prefix, *, gather_bytes=512 * 1024**2):
    b,h,n,d = q.shape
    m = k.shape[2]
    if not 0 <= prefix <= m-n:
        raise ValueError("prefix must precede current queries")
    qb, kb = _blocks(q), _blocks(k)
    scores = _pool(qb,n) @ _pool(kb,m).swapaxes(-1,-2)
    p = ceil(prefix/64)
    count = scores.shape[-1]
    top = max(1,(count-p)//10) if count>p else 0
    starts = mx.arange(qb.shape[2])*64 + m-n
    ends = mx.minimum(starts+63,m-1)
    ids = mx.arange(count)
    forced = (ids<p) | (ids==starts[:,None]//64) | (ids==ends[:,None]//64)
    route = mx.broadcast_to(forced, scores.shape)
    if top:
        chosen = mx.argsort(-scores[...,p:])[...,:top]+p
        route = mx.put_along_axis(route,chosen,mx.array(True),axis=-1)
    # Select the union, masking unused slots and padding rather than duplicating KV.
    take = min(count,p+top+2)
    idx = mx.argsort(mx.where(route,ids,ids+count))[...,:take]
    valid = mx.take_along_axis(route,idx,axis=-1)
    # Bound temporary K+V gathers by splitting query blocks only. Routing
    # still sees the entire key window, including the partial last block.
    width = max(1, gather_bytes // (2 * b * h * take * 64 * d * k.itemsize))
    batch = mx.arange(b)[:, None, None, None]
    heads = mx.arange(h)[None, :, None, None]
    vb = _blocks(v)

    def attend(blocks, indices, live):
        rows = indices[..., None] * 64 + mx.arange(64)
        mask = (live[..., None] & (rows < m)).reshape(-1, 1, 1, take * 64)
        keys = kb[batch, heads, indices].reshape(-1, 1, take * 64, d)
        values = vb[batch, heads, indices].reshape(-1, 1, take * 64, d)
        out = mx.fast.scaled_dot_product_attention(
            blocks.reshape(-1, 1, 64, d), keys, values, scale=d**-0.5, mask=mask
        )
        return out.reshape(b, h, -1, d)

    parts = []
    for start in range(0, qb.shape[2], width):
        span = slice(start, start + width)
        part = attend(qb[:, :, span], idx[:, :, span], valid[:, :, span])
        if width < qb.shape[2]:
            mx.eval(part)  # Release temporary gathers before the next tile.
        parts.append(part)
    return mx.concatenate(parts, 2)[:, :, :n], route


class RoLA:
    def __init__(self, weights):
        self.w = weights

    def _project(self, a, name):
        z = a @ self.w[name+'.weight'].T
        return z*mx.sigmoid(z)

    def append(self, k, v, history=None, *, rotary=None, matrix=None):
        """Commit only finalized KV. Reuse the same frozen history for denoising retries."""
        if k.shape != v.shape or k.ndim != 4 or k.shape[-1]!=128 or k.dtype!=mx.float32 or v.dtype!=mx.float32:
            raise ValueError("expected matching FP32 BHSD keys and values, D=128")
        rank = _position(self._project(k,'proj_k'),rotary,matrix)
        key = _position(k,rotary,matrix)
        value = _position(v,None,matrix)
        summary = rank.swapaxes(-1,-2) @ value
        if history is not None:
            key = mx.concatenate([history.key,key],2)
            value = mx.concatenate([history.value,value],2)
            summary = history.summary + summary
        return History(key,value,summary)

    def __call__(self, q, kv, prefix, *, rotary=None, matrix=None, output_matrix=None):
        if q.ndim!=4 or q.shape[:2]!=kv.key.shape[:2] or q.shape[-1]!=128 or q.dtype!=mx.float32:
            raise ValueError("invalid FP32 queries")
        sparse, route = _sparse(_position(q,rotary,matrix),kv.key,kv.value,prefix)
        lr = _position(self._project(q,'proj_q'),rotary,matrix) @ kv.summary
        lr = lr * mx.rsqrt((lr*lr).mean(-1,keepdims=True)+1.1920928955078125e-7)
        bias = self.w['gate_bias'][:q.shape[1]][None,:,None,None]
        gate = mx.sigmoid(q @ self.w['gate_proj.weight'].T + bias)
        scale = mx.sqrt((sparse*sparse).mean(-1,keepdims=True)+1e-5)
        return _position(sparse+gate*lr*scale,None,output_matrix), route
