# SPDX-License-Identifier: Apache-2.0
# Adapted from Alibaba SparkStreamer serving/pipeline.py (2026).
# Changes: MLX SGF sampling, stereo chunk output and incremental delivery.
"""Single-stream Stage 5 inference. Each iterator owns its history and RNG."""

import time
from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class Segment:
    start: int
    frames: mx.array  # [T,H,W,3], RGB [0,1]
    audio: mx.array  # [2,S]
    elapsed: float
    final: bool = False


def _schedule(shift):
    return [1 - shift * s / (1 + (shift - 1) * s) for s in (1.0, 0.75, 0.5, 0.25)]


def _validate(prompt, tags):
    if prompt.ndim != 2 or prompt.shape[1] != 5120 or tags.shape != (prompt.shape[0],):
        raise ValueError("expected joint H3 prompt [N,5120] with N token tags")
    if not mx.all((tags == 0) | (tags == 1)).item():
        raise ValueError("invalid token tags")


def sample(
    model, prompt, tags, anchor, height, width, chunks, seed, views=None, updates=None
):
    if height % 32 or width % 32 or min(height, width, chunks) < 1:
        raise ValueError(
            "need positive dimensions divisible by 32 and at least one chunk"
        )
    if anchor.shape != (1, height * width // 1024, 96):
        raise ValueError("anchor does not match output dimensions")
    key = mx.random.key(seed)

    def noise(shape):
        nonlocal key
        key, subkey = mx.random.split(key)
        return mx.random.normal(shape, key=subkey)

    # Match the 0.999 keyframe timestep used by the serving model.
    anchor = 0.999 * anchor.astype(mx.float32) + 0.001 * noise(anchor.shape)
    cache = {}

    def predict(i, video, audio, tv, ta, write=False):
        rows = audio.swapaxes(2, 3).reshape(1, -1, 32)
        return model.predict_video(
            prompt,
            anchor,
            video,
            rows,
            tv,
            ta,
            chunk=i,
            cache=cache,
            write=write,
            text_token_tags=tags,
            viewmats=views,
            prefix_cache=prefix_cache,
        )

    times = list(zip(_schedule(12.0), _schedule(3.0)))
    previous = 0
    for i in range(chunks):
        # Accept the latest complete condition only between chunks. All
        # four steps and the cache commit must agree on the same prefix.
        update = updates() if updates is not None else None
        if update is not None:
            prompt, tags = update
        if i == 0 or update is not None:
            _validate(prompt, tags)
            prefix_cache = []
        end = 85 * (i + 1) // 3 - 12
        video = noise((1, 24, 5, height // 16, width // 16))
        audio = noise((1, 2, 32, end - previous))
        previous = end

        for step, (tv, ta) in enumerate(times):
            dv, da = predict(i, video, audio, tv, ta)
            video = video + (1 - tv) * dv.astype(mx.float32)
            audio = audio + (1 - ta) * da.astype(mx.float32)
            mx.eval(video, audio)
            if not (mx.isfinite(video).all() & mx.isfinite(audio).all()).item():
                raise FloatingPointError(f"non-finite chunk {i}, step {step}")
            if step + 1 < len(times):
                nv, na = times[step + 1]
                video = nv * video + (1 - nv) * noise(video.shape)
                audio = na * audio + (1 - na) * noise(audio.shape)
        if i + 1 < chunks:
            predict(i, video, audio, 1.0, 1.0, write=True)
        yield video, audio[0]


def stream(
    model,
    vae,
    prompt,
    tags,
    anchor,
    height,
    width,
    frames,
    seed=0,
    views=None,
    updates=None,
):
    """Yield finalized frames after one lookahead chunk. 24 fps, 32 kHz stereo."""
    if frames < 22 or vae.sampling_rate != 32000:
        raise ValueError("H3 requires >=22 frames and 32 kHz audio")
    chunks = (frames - 5 + 16) // 17 + 1
    start = time.monotonic()
    previous = None
    overlap = None
    sound = None
    origin = 0
    for i, (video, audio) in enumerate(
        sample(model, prompt, tags, anchor, height, width, chunks, seed, views, updates)
    ):
        sound = audio if sound is None else mx.concatenate([sound, audio], -1)
        if previous is not None:
            clip = mx.concatenate([previous, video[:, :, :2]], 2)
            decoded, overlap = vae.decode_window(clip, overlap)
            last = i == chunks - 1
            begin = (i - 1) * 17
            stop = frames if last else begin + 17
            rgb = decoded[0, :, : stop - begin].transpose(1, 2, 3, 0)
            left, right = (round(f * 32000 / 24) for f in (begin, stop))
            # 800 samples per latent. Keep 1.6 seconds of left context for
            # the non-causal BigVGAN filters, plus the available lookahead.
            drop = max(0, left // 800 - origin - 64)
            if drop:
                sound = mx.contiguous(sound[..., drop:])
                origin += drop
            pcm = vae.decode_audio(sound).reshape(2, -1)
            if rgb.shape[0] != stop - begin or pcm.shape[1] + origin * 800 < right:
                raise ValueError("decoder returned insufficient video or audio")
            pcm = pcm[:, left - origin * 800 : right - origin * 800]
            mx.eval(rgb, pcm)
            yield Segment(begin, rgb, pcm, time.monotonic() - start, last)
        previous = video
