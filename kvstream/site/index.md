---
title: "Long context on a consumer GPU"
description: "A llama.cpp fork that keeps the KV cache in host RAM and streams the pages each step needs to the GPU: a 27B model at 250K context on a 16 GB card, with exact split CPU/GPU attention. Each idea with its results on each tested system."
---

<div class="hero">
<div class="hero-grid">
<div>
  <span class="hero-tag">llama.cpp · KV streaming · ROCm/HIP · CUDA</span>
  <h1>Long context on a consumer GPU</h1>
  <p>The KV cache, the part of a model that grows with the conversation, stays in normal RAM, and the pages each step needs are streamed to the card. Nothing is left out: the model still attends the whole context. Forks of llama.cpp for AMD and NVIDIA.</p>
  <div class="hero-actions">
    <a class="btn btn-primary" href="#will-it-run-on-my-card">Will it run on my card?</a>
    <a class="btn" href="./systems.html">Tested systems</a>
    <a class="btn" href="./run.html">How to run</a>
    <a class="btn" href="https://github.com/katalystnord/llama.cpp-kvstream">GitHub</a>
  </div>
</div>
<div class="hero-stats">
  <div class="hero-stat"><b>250K</b><span>tokens of context for a 27B model on a 16 GB RX 9070; plain llama.cpp stops at 48K</span></div>
  <div class="hero-stat"><b>9 to 10x</b><span>faster writing at 125K than letting the cache spill to RAM, on the same card</span></div>
  <div class="hero-stat"><b>4.6 s</b><span>to ask again about a 125K-token document after a restart, instead of 212 s to read it</span></div>
</div>
</div>
</div>

## Will it run on my card?

| | AMD | NVIDIA |
|---|---|---|
| repository | [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd) | [llama.cpp-kvstream-nvidia](https://github.com/katalystnord/llama.cpp-kvstream-nvidia) |
| cards | RDNA 4 (gfx1201) | CUDA |
| tested on | RX 9070, 16 GB | GTX 1650 Max-Q, 4 GB |
| system | Linux with ROCm | Linux with CUDA 12.4 |
| tested models | Qwen3.8 27B and models built on it | Qwen3.5 4B |
| follows | [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) |

The model file still has to fit on the card with some room to spare; only the cache moves out. The cache takes normal
RAM instead: about 9 GB for Qwen3.8 27B at 256K tokens with an 8-bit cache.

The models need attention heads of size 256, and 6 query heads per KV head in the versions measured here. Models of
other shapes (gpt-oss, Mistral Small 3.x) do not stream.

## What you gain

Writing speed of Qwen3.8 27B (3-bit, 8-bit cache, drafting on) against the length of the context, on the RX 9070:

<figure class="figure">
  <img src="./assets/figures/context-dark.svg" alt="Qwen3.8 27B writing speed against context on the RX 9070. Plain llama.cpp: 43.6 tokens per second at 8K, 33.4 at 32K, 35.2 at 45K, and no more fits. Spilling to RAM: 5.2 at 64K and 3.6 at 125K with CPU attention, 3.2 at 125K with the driver paging. KV stream: 55.1 at 8K, 53.2 at 32K, 52.8 at 64K, 33.7 at 125K, 12.0 at 250K">
</figure>

| | RX 9070 desktop, 16 GB | GTX 1650 laptop, 4 GB |
|---|---|---|
| longest context | 48K &rarr; 250K | 43K &rarr; 125K |
| writing, against spilling the cache to RAM | 9 to 10x faster at 125K | 2.6 to 4.5x faster at 64K |

## What it costs

- Writing slows down with depth, because more of the cache crosses the bus for every token: 55 tokens per second at 8K,
  34 at 125K, 12 at 250K on the RX 9070.
- Reading a long document takes time: 212 seconds for 125K tokens on the RX 9070, 36 minutes on the laptop. It can be
  [saved to disk](./ideas/read-once.html) and asked again in seconds.
- While the whole context fits on the card, there is nothing to gain. Use plain llama.cpp, or the upstream forks.

## Try it

- AMD: build and run as described in [how to run](./run.html#on-rocm), at tag `v1-2026-12-11`, the version
  measured here.
- NVIDIA: [how to run](./run.html#on-cuda-raymondhuangs-fork-with-patches).

```bash
# AMD, in llama.cpp-kvstream-amd at tag v1-2026-12-11
UI_DIST=/path/to/llama.cpp/build/tools/ui/dist kvstream/scripts/build-rocm.sh
MODEL=/path/to/Qwen3.8-27B.gguf kvstream/scripts/serve-long.sh 204800 8090
python3 kvstream/bench/longctx.py 8090 125000     # hides a code word in 125K tokens and asks for it
```

## On top of streaming

Each has its own page: what it is, how it works, results, limits, how to use it.

| | RX 9070 desktop | GTX 1650 laptop |
| --- | --- | --- |
| [Split attention](./ideas/split-attention.html): the CPU attends the oldest part of the cache where it lies, the card the rest, and the parts merge exactly | Saluki 27B at 150K: 8.9 &rarr; 11.3 t/s with a fixed share (+27%), 11.0 with the automatic one (+24%) | Qwen3.5 4B at 125K: 7.0 &rarr; 8.3 t/s (+19%) |
| [CPU attention kernel](./ideas/cpu-attention.html) for the split | 2 to 2.3x faster on the CPU | ported, not measured on its own |
| [A larger GPU pool](./ideas/gpu-pool.html) for models with small weights | Saluki 27B at 125K: 16.2 &rarr; 30.2 t/s (+86%) | not measured |
| [8-bit V cache](./ideas/q8-v-cache.html) | long context usable for coding; 8 to 35% slower than 4-bit V | not measured |
| [Read once, ask later](./ideas/read-once.html) | 125K document: 212 s to read, 4.6 s to restore and answer | 36 min to read, 28 s to restore and answer |

## What does not help

- Split attention together with drafting: no gain.
- Split attention where the whole context is on the card: nothing streams, so nothing is split.

## What was measured, and when

The results are from December 2026, on the versions of that time: AMD tag `v1-2026-12-11`, and Raymond Huang's
`bcf1a81d6` with [six patches](https://github.com/katalystnord/llama.cpp-kvstream/tree/main/kvstream/cuda/patches). The current versions follow their upstreams and have not been
measured yet. Compare numbers within a row, not between the two computers: models and settings differ
([tested systems](./systems.html)). Every number has its log in `kvstream/results/` and its script in
`kvstream/bench/`.

## Where this comes from

| layer | author | what it brings |
| --- | --- | --- |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the ggml authors | everything else |
| [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | RaymondHuang210129 | adaptive KV streaming, on CUDA |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | stew675 | RDNA kernel work |
| [achyudh/llama.cpp](https://github.com/achyudh/llama.cpp), branch `feature/adaptive-kv-stream-rocm` | achyudh | the KV stream for RDNA 4 in ROCm/HIP, RDNA 4 kernels, MTP and n-gram drafting |
| this repository | Katalyst Nord | the 8-bit V streaming kernel, split attention, the CPU attention kernel, the measurements |

MIT, as llama.cpp. For agents and automation, start with [llms.txt](./llms.txt).
