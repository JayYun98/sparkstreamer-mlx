# SPDX-License-Identifier: Apache-2.0
"""Publish a local event playlist atomically, with an optional MP4 remux."""

import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np


def publish(segments, destination):
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = directory / "live.m3u8"
    playlist = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        "#EXT-X-TARGETDURATION:1",
        "#EXT-X-PLAYLIST-TYPE:EVENT",
        "#EXT-X-MEDIA-SEQUENCE:0",
    ]

    def update():
        temporary = directory / "pending.m3u8"
        temporary.write_text("\n".join(playlist) + "\n")
        temporary.replace(manifest)

    started = time.perf_counter()
    position = 0
    last_published = 0.0
    buffered_until = 0.0
    # AAC-LC encodes 1024 samples per packet. Carry the fraction across
    # cuts and discard encoder priming so timestamps never overlap.
    pending = np.empty((0, 2), dtype="<i2")
    encoded = 0
    for i, segment in enumerate(segments):
        frames = segment.frames
        count, h, w, c = frames.shape
        if c != 3 or segment.start != position or not 0 < count <= 22:
            raise ValueError("invalid video segment")
        if segment.audio.shape != (
            2,
            round((position + count) * 32000 / 24) - round(position * 32000 / 24),
        ):
            raise ValueError("invalid audio segment")
        rgb = np.array(mx.clip(frames * 255 + 0.5, 0, 255).astype(mx.uint8))
        pcm = np.array(mx.clip(segment.audio.T, -1, 1) * 32767).astype("<i2")
        pcm = np.concatenate((pending, pcm))
        cut = len(pcm) if segment.final else len(pcm) // 1024 * 1024
        pending, pcm = pcm[cut:], pcm[:cut]
        path = directory / f"{i:05}.ts"
        with tempfile.TemporaryDirectory() as tmp:
            wav = str(Path(tmp) / "audio.wav")
            with wave.open(wav, "wb") as f:
                f.setparams((2, 2, 32000, 0, "NONE", "NONE"))
                f.writeframes(pcm.tobytes())
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    "24",
                    "-i",
                    "pipe:0",
                    "-itsoffset",
                    str(encoded / 32000 - position / 24),
                    "-i",
                    wav,
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "veryfast",
                    "-tune",
                    "zerolatency",
                    "-c:a",
                    "aac",
                    "-bsf:a",
                    "noise=drop=eq(n\\,0)",
                    "-muxdelay",
                    "0",
                    "-output_ts_offset",
                    str(position / 24),
                    "-f",
                    "mpegts",
                    str(path),
                ],
                input=rgb.tobytes(),
                check=True,
            )
        playlist += [f"#EXTINF:{count / 24:.6f},", path.name]
        encoded += cut
        position += count
        update()
        elapsed = time.perf_counter() - started
        # Simulate a player starting immediately on receipt of segment zero.
        stall = max(0.0, elapsed - buffered_until) if i else 0.0
        buffered_until = max(buffered_until, elapsed) + count / 24
        print(
            json.dumps(
                {
                    "segment": i,
                    "frames": position,
                    "elapsed": elapsed,
                    "interval_seconds": elapsed - last_published,
                    "stall_seconds": stall,
                    "generated": segment.elapsed,
                    "playback": position / 24,
                }
            ),
            flush=True,
        )
        last_published = elapsed
    if not position:
        raise ValueError("empty stream")
    playlist.append("#EXT-X-ENDLIST")
    update()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(manifest),
            "-c:v",
            "copy",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "aac",
            "-t",
            str(position / 24),
            "-movflags",
            "+faststart",
            str(directory / "video.mp4"),
        ],
        check=True,
    )
