# SparkStreamer RoLA on Apple Silicon

Experimental component of an unofficial fork of [AlibabaResearch/SparkDiffusion](https://github.com/AlibabaResearch/SparkDiffusion/tree/e5cce5c7cbfec0d5fa415234668ee97118773f20). Implements FP32 block routing, gathered SDPA, gated rank-128 correction and incremental KV summaries. The rest of the upstream video pipeline still requires its original environment. No weights are included.

## Reproduction

Run from the checkout root with Python 3.12, MLX 0.32.4, NumPy, curl and PyTorch (CPU reference only). The [model terms](https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8/blob/main/LICENSE) apply separately; only fetch weights if authorized. The helper requests the safetensors header and four block-0 tensors over HTTPS and writes to a new file outside this repository.

    python -m sparkstreamer.mlx.fetch ../block0.npz
    MLX_ENABLE_TF32=0 python -m sparkstreamer.mlx.benchmark ../block0.npz

For each layer call model.append(k, v, history) with new BHSD tensors only. Pass the returned History to model(q, kv, prefix_rows). Keep the old history frozen until a denoising step is finalized. Rebuild after eviction, changes to the prefix, camera transforms or weights. Query rows must be the current suffix. Optional camera inputs are precomputed matrices, not raw poses. The benchmark checks the no-position path against the upstream CPU provider and compares cached and uncached outputs. Top-k tie ordering can differ across devices.

## M5 Pro, 56 heads, head dimension 128

Median ms over seven alternating trials after one warm-up. Random FP32 QKV, real first-layer RoLA parameters. Query length N, key length 3N+64, prefix 64, 64-row tiles, 10% routing plus mandatory tiles. Cached time includes appending the new chunk, excludes frozen history construction. Dense SDPA is a timing baseline with different semantics. [Full samples](m5-pro.json).

| N | Dense SDPA | RoLA | RoLA with history |
|---:|---:|---:|---:|
|512|4.347|7.604|6.915|
|2048|67.728|51.770|48.542|
|4096|295.425|162.257|158.205|

These times exclude the other transformer operations, denoising loop, video/audio decoding and transport. No video fps claim follows from them.
