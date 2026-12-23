# SPDX-License-Identifier: Apache-2.0
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import mlx.core as mx
except ImportError as exc:
    raise unittest.SkipTest("requires Apple MLX") from exc

from sparkstreamer.mlx.output import publish
from sparkstreamer.mlx.pipeline import stream


class PipelineTest(unittest.TestCase):
    def test_rollout(self):
        commits = []
        prefixes = []

        class Model:
            def predict_video(
                self, prompt, anchor, v, a, tv, ta, *, chunk, write, **kwargs
            ):
                prefix = kwargs["prefix_cache"]
                if not prefix:
                    prefixes.append(prompt.shape[0])
                    prefix.append(prompt.shape[0])
                if write:
                    commits.append((chunk, tv, ta))
                return mx.zeros_like(v), mx.zeros((1, 2, 32, a.shape[1] // 2))

        class VAE:
            sampling_rate = 32000

            def decode_window(self, z, overlap):
                return mx.ones((1, 3, 22, 32, 32)) * 0.25, None

            def decode_audio(self, z):
                return mx.zeros((2, 1, z.shape[-1] * 800))

        updates = iter([None, None, (mx.zeros((3, 5120)), mx.ones(3))])
        segments = stream(
            Model(),
            VAE(),
            mx.zeros((2, 5120)),
            mx.ones(2),
            mx.zeros((1, 1, 96)),
            32,
            32,
            39,
            updates=lambda: next(updates),
        )
        first = next(segments)
        self.assertEqual(first.frames.shape, (17, 32, 32, 3))
        second = next(segments)
        self.assertEqual(second.start, 17)
        self.assertEqual(second.frames.shape[0], 22)
        self.assertEqual(prefixes, [2, 3])
        self.assertEqual(commits, [(0, 1.0, 1.0), (1, 1.0, 1.0)])
        self.assertEqual(first.audio.shape[1] + second.audio.shape[1], 52000)
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("requires FFmpeg")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "stream"

            def output():
                yield first
                self.assertNotIn("ENDLIST", (dest / "live.m3u8").read_text())
                yield second

            publish(output(), dest)
            self.assertIn("ENDLIST", (dest / "live.m3u8").read_text())
            # Each TS file is encoded separately, but AAC packet timestamps
            # must advance by exactly 1024 samples across the cut (90 kHz clock).
            pts = []
            for part in sorted(dest.glob("*.ts")):
                packets = json.loads(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "a",
                            "-show_packets",
                            "-show_entries",
                            "packet=pts",
                            "-of",
                            "json",
                            str(part),
                        ]
                    )
                )["packets"]
                pts.extend(packet["pts"] for packet in packets)
            self.assertEqual(len(pts), 51)
            for i, stamp in enumerate(pts):
                self.assertAlmostEqual(stamp, i * 2880, delta=2)
            info = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_streams",
                        "-of",
                        "json",
                        str(dest / "video.mp4"),
                    ]
                )
            )
            v, a = info["streams"]
            self.assertEqual(v["nb_frames"], "39")
            self.assertEqual(a["channels"], 2)
            self.assertAlmostEqual(
                float(v["duration"]), float(a["duration"]), delta=1 / 24
            )
