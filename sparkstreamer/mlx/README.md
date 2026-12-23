# SparkStreamer RoLA on Apple Silicon

Experimental component of an unofficial fork of [AlibabaResearch/SparkDiffusion](https://github.com/AlibabaResearch/SparkDiffusion/tree/e5cce5c7cbfec0d5fa415234668ee97118773f20). Implements FP32 block routing, gathered SDPA, gated rank-128 correction and incremental KV summaries. The [MLX generation path](#experimental-h3-image-to-video-path) is separate from upstream CUDA serving. No weights are included.

## Reproduction

Run from the checkout root with Python 3.12, MLX 0.32.4, NumPy, curl and PyTorch (CPU reference only). The [model terms](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8/blob/main/LICENSE) apply separately; only fetch weights if authorized. The helper requests the safetensors header and four block-0 tensors over HTTPS and writes to a new file outside this repository.

    python -m sparkstreamer.mlx.fetch ../block0.npz
    MLX_ENABLE_TF32=0 python -m sparkstreamer.mlx.benchmark ../block0.npz

For each layer call model.append(k, v, history) with new BHSD tensors only. Pass the returned History to model(q, kv, prefix_rows). Keep the old history frozen until a denoising step is finalized. Rebuild after eviction, changes to the prefix, camera transforms or weights. Query rows must be the current suffix. Optional camera inputs are precomputed matrices, not raw poses. The benchmark checks the no-position path against the upstream CPU provider and compares cached and uncached outputs. Top-k tie ordering can differ across devices.

## M5 Pro, 56 heads, head dimension 128

Pre-tiling baseline (74f5c7a). Median ms over seven alternating trials after one warm-up. Random FP32 QKV, real first-layer RoLA parameters. Query length N, key length 3N+64, prefix 64, 64-row tiles, 10% routing plus mandatory tiles. Cached time includes appending the new chunk, excludes frozen history construction. Dense SDPA is a timing baseline with different semantics. [Full samples](m5-pro.json).

| N | Dense SDPA | RoLA | RoLA with history |
|---:|---:|---:|---:|
|512|4.347|7.604|6.915|
|2048|67.728|51.770|48.542|
|4096|295.425|162.257|158.205|

These times exclude the other transformer operations, denoising loop, video/audio decoding and transport. No video fps claim follows from them.

## Experimental H3 image-to-video path

This is a separate inference path, not a replacement for upstream CUDA serving. It targets one Apple Silicon GPU. The MLX path uses the merged transformer’s packed E4M3 codes and E8M0 scales with BF16 activations (weight-only MXFP8), a four-step sampler with separate video/audio schedules, raw KV history, a still-image encoder, and video ViT and stereo audio decoders. The local Diffusers VAE bundle is required; Torch handles checkpoint import, CPU glue and non-still encoding. Precomputed joint image/text embeddings avoid loading the large Qwen encoder at generation time.

### Inputs

Use Python 3.12 with FFmpeg/ffprobe on PATH. In your own environment:

    python -m pip install -r sparkstreamer/mlx/requirements.txt

Keep model files outside the repository. Review the separate [H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before use. Prepare this layout:

- ROOT/transformer: the ten safetensors shards and their original index from [merged/transformer](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8/tree/main/merged/transformer).
- ROOT/vae and ROOT/audio_vae: complete Diffusers subfolders from [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main). Follow the [upstream decoder conversion guidance](../../docs/rocm.md) when preparing a corrected bundle.
- A still image and a matching safetensors condition with prompt_embeds [N,5120] and text_token_tags [N] from [upstream condition preparation](../../docs/inference.md). The image is independently center cropped and encoded, so use the same image at the target dimensions.

    MLX_ENABLE_TF32=0 python -m sparkstreamer.mlx.generate \
      --root /path/to/ROOT --image anchor.png --condition condition.safetensors \
      --width 448 --height 256 --frames 39 --output /path/to/new-directory

Replace --condition with --image-only for the **experimental ablation**: no language or vision tokens, only the VAE anchor. This is not the conditioning distribution used by the released model. The optional --prompt mode requires Transformers with Qwen3VL support and ROOT/{text_encoder,tokenizer,processor}; the full BF16 language encoder alone is too large for comfortable execution on a 64 GB Mac. It has not been verified on this machine.

For the [M5 Pro runs](m5-pro-video.json), use `--image-only --seed 42` in place of `--condition condition.safetensors`, keeping 448×256 and 39 frames. Supply your own image. The 160×96 run produced color blocks and is not recommended. The two runs used separate processes, in ascending resolution order, without resetting the OS file cache. No speed comparison between resolutions should be inferred from setup time.

### Changing conditions while generating

Add `--watch-condition` alongside `--condition`. Prepare a new condition for the same anchor and replace the watched file by atomic rename on the same filesystem. The sampler reads only the latest version between chunks. It rebuilds the prefix cache and retains the audiovisual history. In-flight chunks and already generated lookahead do not change. The CLI does not run an online text encoder for these updates.

### Output and limits

Read live.m3u8 as an HLS event playlist from a local HTTP server while generation runs. The command writes video.mp4 after the final segment. It does not launch a network service. The first segment needs two sampled chunks. Each later segment advances by 17 frames at 24 fps (0.708 s), with a partial tail. JSON timings include setup, segment availability and final mux. Compare time between publications with segment duration: incremental delivery alone does not establish real-time throughput. `stall_seconds` models immediate playback of segment zero without network or player buffering. `elapsed` starts after setup; `total_seconds` also includes setup. `peak_mlx_bytes` excludes Torch and other process memory.

The MLX path uses the denoiser for cache commits. No SGF+ writer corrections, multi-GPU execution, camera file import or unlimited session length are claimed. Audio retains up to 64 preceding latent tokens and the available lookahead. Use short runs. Lower --keep-shards to trade disk reads for lower memory use. The model is trained at 1344×768; smaller sizes are experimental.

### Verification

    MLX_ENABLE_TF32=0 H3_MERGED=/path/to/ROOT/transformer H3_VAE_ROOT=/path/to/ROOT \
      python -m unittest discover -s tests -p 'test_mlx_*.py' -v

The suite checks the small transformer against a PyTorch oracle, actual packed projection bytes against a CPU reconstruction, cache parity, VAE transforms and HLS/MP4 timing. Missing checkpoint tests are skipped unless both environment variables are set. The stream test uses synthetic values and is not a video quality test.
