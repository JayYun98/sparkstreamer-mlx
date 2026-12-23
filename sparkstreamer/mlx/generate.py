# SPDX-License-Identifier: Apache-2.0
"""Local SparkStreamer Stage 5: image + optional joint prompt -> HLS and MP4."""

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image, ImageOps

from .output import publish
from .pipeline import _schedule, stream
from .transformer import SparkARTransformer
from .vae import H3VAE
from .weights import Weights


def encode(root, image, prompt):
    import torch
    from transformers import (
        AutoProcessor,
        AutoTokenizer,
        Qwen3VLForConditionalGeneration,
    )

    from ..backends.minimax_h3.official_codec import encode_joint_prompt_condition

    processor = AutoProcessor.from_pretrained(root / "processor", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        root / "text_encoder",
        local_files_only=True,
        dtype=torch.bfloat16,
        use_safetensors=True,
    ).eval()
    with torch.inference_mode():
        features, tags = encode_joint_prompt_condition(
            image,
            prompt,
            processor=processor,
            tokenizer=tokenizer,
            text_encoder=encoder,
            device="cpu",
        )
    return mx.array(features.float().numpy()), mx.array(tags.numpy())


class Conditions:
    """Poll a single atomically replaced file, never an accumulating queue."""

    def __init__(self, path):
        self.path = path
        self.version = None

    def __call__(self):
        stat = self.path.stat()
        version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self.version == version:
            return None
        data = mx.load(str(self.path))
        prompt = data["prompt_embeds"]
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        tags = data["text_token_tags"].reshape(-1)
        if not prompt.size or not mx.isfinite(prompt).all().item():
            raise ValueError("expected finite, non-empty joint embeddings")
        self.version = version
        return prompt, tags


def generate(args):
    if not mx.metal.is_available():
        raise RuntimeError("Metal GPU required")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(512 * 1024**2)
    started = time.monotonic()
    weights = Weights(args.root / "transformer", args.keep_shards)
    for shard in set(weights.files.values()):
        if not (weights.directory / shard).is_file():
            raise FileNotFoundError(shard)
    with Image.open(args.image) as source:
        image = ImageOps.fit(
            source.convert("RGB"),
            (args.width, args.height),
            method=Image.Resampling.LANCZOS,
        )
    conditions = Conditions(args.condition) if args.condition else None
    if conditions:
        prompt, tags = conditions()
    elif args.image_only:
        prompt, tags = mx.zeros((0, 5120)), mx.zeros((0,), mx.int32)
    else:
        prompt, tags = encode(args.root, image, args.prompt)
    vae = H3VAE(args.root)
    anchor = vae.encode_image(image, height=args.height, width=args.width)
    mx.eval(anchor, prompt, tags)
    # The anchor has been materialized; the CPU encoder is no longer needed.
    del vae.video.encoder
    gc.collect()
    print(json.dumps({"anchor_seconds": time.monotonic() - started}), flush=True)
    model = SparkARTransformer(weights)
    model.prepare_modulations([*zip(_schedule(12.0), _schedule(3.0)), (1.0, 1.0)])
    weights.shards.clear()
    mx.clear_cache()
    print(json.dumps({"setup_seconds": time.monotonic() - started}), flush=True)
    segments = stream(
        model,
        vae,
        prompt,
        tags,
        anchor,
        args.height,
        args.width,
        args.frames,
        args.seed,
        updates=conditions if args.watch_condition else None,
    )
    publish(segments, args.output)
    total = time.monotonic() - started
    print(
        json.dumps(
            {
                "total_seconds": total,
                "end_to_end_fps": args.frames / total,
                "peak_mlx_bytes": mx.get_peak_memory(),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--condition",
        type=Path,
        help="Prepared joint prompt safetensors for the same image",
    )
    mode.add_argument("--prompt", help="Requires the full local Qwen3-VL encoder")
    mode.add_argument(
        "--image-only",
        action="store_true",
        help="Experimental: omit Qwen prefix; keep image anchor",
    )
    parser.add_argument(
        "--watch-condition",
        action="store_true",
        help="Read atomic changes to --condition at chunk boundaries",
    )
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=39)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-shards", type=int, default=10)
    args = parser.parse_args()
    if args.watch_condition and not args.condition:
        parser.error("--watch-condition requires --condition")
    if (
        args.output.exists()
        or args.frames < 22
        or any(x <= 0 or x % 32 for x in (args.height, args.width))
    ):
        parser.error(
            "use a new output directory, >=22 frames and dimensions divisible by 32"
        )
    generate(args)


if __name__ == "__main__":
    main()
