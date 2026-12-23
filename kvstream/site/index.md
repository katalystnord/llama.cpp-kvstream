---
title: "Long context on a consumer GPU"
description: "A llama.cpp fork that keeps the KV cache in host RAM and streams the pages each step needs to the GPU: a 27B model at 250K context on a 16 GB card, with exact split CPU/GPU attention. Each idea with its results on each tested system."
---

<div class="hero">
<div class="hero-grid">
<div>
  <span class="hero-tag">llama.cpp · KV streaming · ROCm/HIP · CUDA</span>
  <h1>Long context on a consumer GPU</h1>
  <p>A llama.cpp fork that keeps the KV cache in host RAM and streams the pages each step needs to the GPU. At depth the CPU attends over part of the cache in parallel with the GPU, and the two parts merge exactly. The logs and scripts behind the results are in the repository.</p>
  <div class="hero-actions">
    <a class="btn btn-primary" href="#ideas-and-results-by-system">Ideas and results</a>
    <a class="btn" href="./systems.html">Tested systems</a>
    <a class="btn" href="./run.html">How to run</a>
    <a class="btn" href="https://github.com/katalystnord/llama.cpp-kvstream">GitHub</a>
  </div>
</div>
<div class="hero-stats">
  <div class="hero-stat"><b>250K</b><span>tokens of context for a 27B model on a 16 GB RX 9070; plain llama.cpp stops at 48K</span></div>
  <div class="hero-stat"><b>+27%</b><span>writing speed at 150K with split attention at a fixed share, exact merge; +19% on a GTX 1650 laptop with the share found automatically</span></div>
  <div class="hero-stat"><b>4.6 s</b><span>to ask again about a 125K-token document after a restart, instead of 212 s to read it</span></div>
</div>
</div>
</div>

## Ideas and results by system

Each idea has its own page with the same layout: what it is, how it works, results on each tested system, limits, and how to use it. The headline result per system:

@@MATRIX@@

"Not measured" means no run on that system yet. Numbers compare the idea off against on, within one system; models and settings differ between systems ([tested systems](./systems.html)). A new system adds a column here and a row in each idea's results.

## Writing speed against context

Qwen3.8 27B (3-bit), 8-bit cache, MTP drafting, on the RX 9070 desktop. Plain llama.cpp stops at 48K; spilling the cache to RAM is 9 to 10 times slower than the stream at 125K. [Details and the laptop numbers](./ideas/kv-streaming.html).

<figure class="figure">
  <img src="./assets/figures/context-dark.svg" alt="Qwen3.8 27B writing speed against context on the RX 9070. Plain llama.cpp: 43.6 tokens per second at 8K, 33.4 at 32K, 35.2 at 45K, and no more fits. Spilling to RAM: 5.2 at 64K and 3.6 at 125K with CPU attention, 3.2 at 125K with the driver paging. KV stream: 55.1 at 8K, 53.2 at 32K, 52.8 at 64K, 33.7 at 125K, 12.0 at 250K">
</figure>

<div class="two-col" markdown="1">
<div markdown="1">

<figure class="figure">
  <img src="./assets/figures/split-dark.svg" alt="Saluki 27B at 150K: 8.9 tokens per second without the split, 11.3 with 30% of the streamed pages on the CPU, 11.7 with 40%; if the CPU part took no time, 12.6 at 30% and 16.3 at 50%">
</figure>

**[Split attention](./ideas/split-attention.html):** the CPU attends over the oldest pages in place while the GPU attends over the rest. +27% at 150K on the RX 9070 with a fixed share (+24% with the automatic one), +19% at 125K on the GTX 1650.

</div>
<div markdown="1">

<figure class="figure">
  <img src="./assets/figures/reask-dark.svg" alt="A 125K-token document on the RX 9070: 212 seconds to read it, 4.6 seconds to restore it from disk and answer, 4.8 seconds to answer while it is still loaded">
</figure>

**[Read once, ask later](./ideas/read-once.html):** a document read once is saved with its cache and questioned again in seconds after a restart.

</div>
</div>

## Quick start

In [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd) at tag `v1-2026-12-11`, on Linux with ROCm and an RDNA 4 GPU (gfx1201):

```bash
UI_DIST=/path/to/llama.cpp/build/tools/ui/dist kvstream/scripts/build-rocm.sh
MODEL=/path/to/Qwen3.8-27B.gguf kvstream/scripts/serve-long.sh 204800 8090
LLAMA_KV_SPLIT=auto MODEL=... kvstream/scripts/serve-long.sh 163840 8090
python3 kvstream/bench/longctx.py 8090 125000
```

On NVIDIA, the ideas run in RaymondHuang's CUDA streaming fork with six patches from this work. Both paths: [how to run](./run.html).

## What it does not do

- Only models whose attention has head size 256 and 6 query heads per KV head stream (Qwen3.8 27B and models built on it). Other shapes need kernel variants that do not exist yet.
- The AMD version is HIP, tested on Linux with ROCm (7.1, 7.2 and 10.2) and RDNA 4 GPUs.
- The results were measured on versions from December, based on llama.cpp from 2026-10-21 (AMD). The current versions follow their upstreams and have not been measured yet.

## Where this comes from

| layer | author | what it brings |
| --- | --- | --- |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the ggml authors | everything else |
| [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | RaymondHuang210129 | adaptive KV streaming, on CUDA |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | stew675 | RDNA kernel work |
| [achyudh/llama.cpp](https://github.com/achyudh/llama.cpp), branch `feature/adaptive-kv-stream-rocm` | achyudh | the KV stream for RDNA 4 in ROCm/HIP, RDNA 4 kernels, MTP and n-gram drafting |
| this repository | Katalyst Nord | the 8-bit V streaming kernel, split attention, the CPU attention kernel, the copy stall fix, the measurements |

MIT, as llama.cpp. For agents and automation, start with [llms.txt](./llms.txt).
