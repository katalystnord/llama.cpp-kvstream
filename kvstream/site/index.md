---
title: "Long context on a 16 GB GPU"
description: "A llama.cpp fork that runs a 27B model at up to 250K tokens of context on a 16 GB GPU by streaming the KV cache from host RAM, with exact split CPU/GPU attention. Measured against plain llama.cpp and both ways of spilling the cache to RAM."
---

<div class="hero">
  <span class="hero-tag">llama.cpp · KV streaming · ROCm/HIP · CUDA</span>
  <h1>A 27B model at 250K context on a 16 GB card</h1>
  <p>A llama.cpp fork that keeps the KV cache in host RAM and streams the pages each step needs to the GPU. At depth, the CPU attends over part of the cache in parallel with the GPU, and the two parts merge exactly. On a 16 GB RX 9070, plain llama.cpp stops at 48K tokens of context; the stream reaches 250K. Every number on this site has a log and a script in the repository.</p>
  <div class="hero-actions">
    <a class="btn btn-primary" href="./results.html">All results</a>
    <a class="btn" href="#quick-start">Quick start</a>
    <a class="btn" href="./split-attention.html">Split attention</a>
    <a class="btn" href="https://github.com/katalystnord/llama.cpp-kvstream">GitHub</a>
  </div>
</div>

<div class="stat-row">
  <div class="stat"><span class="stat-value">48K &rarr; 250K</span><span class="stat-label">context for Qwen3.8 27B on a 16 GB RX 9070</span></div>
  <div class="stat"><span class="stat-value">9 to 10x</span><span class="stat-label">faster writing at 125K than spilling the cache to RAM</span></div>
  <div class="stat"><span class="stat-value">+27%</span><span class="stat-label">split attention, Saluki 27B at 150K (8.9 &rarr; 11.3 t/s)</span></div>
  <div class="stat"><span class="stat-value">3.5 min &rarr; 5 s</span><span class="stat-label">asking a 125K document again, restored from disk</span></div>
  <div class="stat"><span class="stat-value">2.9x</span><span class="stat-label">context on a 4 GB NVIDIA laptop GPU, same approach</span></div>
</div>

<div class="card-grid">
  <a class="card" href="./results.html">
    <span class="card-title">Results and how to run</span>
    <span class="card-desc">Every table, the tested systems, the long-context probe, the 8-bit V cache, Saluki 27B with vision to 250K, and the comparison with <code>--no-kv-offload</code>.</span>
  </a>
  <a class="card" href="./split-attention.html">
    <span class="card-title">Split attention</span>
    <span class="card-desc">The CPU attends over the oldest pages in place while the GPU attends over the rest; the parts merge exactly through their log-sum-exp.</span>
  </a>
  <a class="card" href="./copy-stall.html">
    <span class="card-title">The copy stall, fixed</span>
    <span class="card-desc">A deadlock between the stream's page copies and HIP's write-backs in one SDMA queue: cause, evidence, fix and verification.</span>
  </a>
  <a class="card" href="./nvidia-laptop.html">
    <span class="card-title">Example: an NVIDIA laptop GPU</span>
    <span class="card-desc">GTX 1650 Max-Q (4 GB, 35 W) on PCIe 3.0 with RaymondHuang's CUDA fork and six patches from this work.</span>
  </a>
</div>

## Writing speed against context

<div class="two-col wide-left" markdown="1">
<div markdown="1">

<figure class="figure">
  <img src="./assets/figures/context-dark.svg" alt="Qwen3.8 27B writing speed against context. Plain llama.cpp: 43.6 tokens per second at 8K, 33.4 at 32K, 35.2 at 45K, and no more fits. Spilling to RAM: 5.2 at 64K and 3.6 at 125K with CPU attention, 3.2 at 125K with the driver paging. KV stream: 55.1 at 8K, 53.2 at 32K, 52.8 at 64K, 33.7 at 125K, 12.0 at 250K">
</figure>

</div>
<div markdown="1">

[Qwen3.8 27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (3-bit), 8-bit cache, MTP drafting, on an RX 9070 desktop (16 GB, PCIe 4.0, DDR4). Writing speed in tokens per second:

| context | plain | spill: CPU attention | spill: driver paging | KV stream |
| --- | --- | --- | --- | --- |
| 8K | 43.6 | | | 55.1 |
| 32K | 33.4 | | | 53.2 |
| 45K | 35.2 | | | |
| 64K | does not fit | 5.2 | | 52.8 |
| 125K | does not fit | 3.6 | 3.2 | 33.7 |
| 250K | does not fit | | | 12.0 |

Reading a 125K-token prompt takes 4.6 minutes with the stream (456 t/s), 6.6 minutes spilled with CPU attention (316 t/s) and 21 minutes with the driver paging (101 t/s). 250K takes 12.6 minutes with the stream (330 t/s).

</div>
</div>

- **Plain** is an everyday llama.cpp build (Vulkan); the stream is this fork (HIP). Below 48K nothing streams yet, so the stream's higher writing speed there comes from the fork's build and kernels, not from streaming. The Vulkan build reads faster at short depth (812 against 705 t/s at 8K).
- **Spilling** is what llama.cpp offers when the cache does not fit: `--no-kv-offload` (cache in RAM, attention on the CPU), or letting the GPU driver page memory to RAM (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`).

## What each piece adds

| piece | from | effect, measured on the RX 9070 desktop |
| --- | --- | --- |
| KV streaming | achyudh's fork | context 48K &rarr; 250K on 16 GB; at 125K about 9 to 10x faster writing than spilling the cache to RAM |
| 8-bit V cache in the streaming kernel | this repository | long context usable for coding (the 4-bit V cache made the model loop); 8 to 35% slower than 4-bit |
| a larger GPU share of the cache for small models | this repository | Saluki at 125K: 16.2 &rarr; 30.2 t/s (+86%) |
| split attention (CPU and GPU at once) | this repository | Saluki at 150K: 8.9 &rarr; 11.3 t/s (+27%); off where it does not pay |
| CPU attention kernel | this repository | 2 to 2.3x faster on the CPU (the part the split runs) |
| copy stall fix | this repository | deep reads that stalled 7 of 11 times: 6 of 6 clean, no loss of speed |
| save the read document to disk | llama.cpp's slot save, measured here | asking about a 125K document again: 3.5 min &rarr; about 5 s |

## Split attention and read once, ask later

<div class="two-col" markdown="1">
<div markdown="1">

<figure class="figure">
  <img src="./assets/figures/split-dark.svg" alt="Saluki 27B at 150K: 8.9 tokens per second without the split, 11.3 with 30% of the streamed pages on the CPU, 11.7 with 40%; if the CPU part took no time, 12.6 at 30% and 16.3 at 50%">
</figure>

At depth most of the cache crosses PCIe for every written token. With `LLAMA_KV_SPLIT=auto` the CPU attends over the oldest pages in place in RAM while the GPU attends over the rest, and the GPU merges the two parts exactly. Auto finds the CPU's share by measuring and stays off where the split does not pay, such as with speculative decoding. [How it works](./split-attention.html).

</div>
<div markdown="1">

<figure class="figure">
  <img src="./assets/figures/reask-dark.svg" alt="A 125K-token document: 212 seconds to read it, 4.6 seconds to restore it from disk and answer, 4.8 seconds to answer while it is still loaded">
</figure>

A long document read once can be saved with its cache (4.2 GB at 125K) and questioned again after a restart within seconds: restoring the slot takes 2.7 s, and the next question reads only its own tokens. [The measurement](./results.html#read-once-ask-later-220-w-benchrun-save-restoresh).

</div>
</div>

## Tested systems

<div class="two-col" markdown="1">
<div markdown="1">

The numbers come from these systems. They are examples of where the stream has been measured, not requirements.

| | AMD desktop | NVIDIA laptop |
| --- | --- | --- |
| GPU | RX 9070 (non-XT), 16 GB | GTX 1650 Max-Q, 4 GB, 35 W |
| CPU | Ryzen 9 5900X | Core i7-9750H |
| Memory | dual-channel DDR4-3200 | dual-channel DDR4-2667 |
| Bus | PCIe 4.0 x16 | PCIe 3.0 x16 |
| Stack | this fork, ROCm 7.1, 7.2 and 10.2 (logged runs: 7.1) | CUDA 12.4, RaymondHuang's fork + 6 patches |

</div>
<div markdown="1">

On the laptop GPU, with Qwen3.5 4B, the stream reaches 2.9 times plain llama.cpp's largest context at a cost of at most 1.2% where both run. At 64K it writes 2.6 times faster than CPU attention and 4.5 times faster than driver paging. Split attention adds 19 to 25% at 125K. [Details](./nvidia-laptop.html).

The upstream fork's own numbers (100+ t/s) come from an RX 9070 XT with IQ4_XS weights, a 4-bit V cache, PCIe 5.0 and DDR5, and are not directly comparable with the 8-bit V cache numbers here.

</div>
</div>

## Quick start

<div class="two-col" markdown="1">
<div markdown="1">

Linux, ROCm and an RDNA 4 GPU (`gfx1201`):

```bash
UI_DIST=/path/to/llama.cpp/build/tools/ui/dist kvstream/scripts/build-rocm.sh
MODEL=/path/to/Qwen3.8-27B.gguf kvstream/scripts/serve-long.sh 204800 8090
LLAMA_KV_SPLIT=auto MODEL=... kvstream/scripts/serve-long.sh 163840 8090
python3 kvstream/bench/longctx.py 8090 125000
```

Options, the probe and every run script: [results and how to run](./results.html).

</div>
<div markdown="1">

**What it does not do**

- Only models whose attention has head size 256 and 6 query heads per KV head stream (Qwen3.8 27B and models built on it). Other shapes need kernel variants that do not exist yet.
- This fork is tested on Linux with ROCm and RDNA 4. On NVIDIA, use RaymondHuang's CUDA fork with the patches in `kvstream/second-machine/patches/`.
- Based on llama.cpp from 2026-10-21, not rebased onto current upstream.

</div>
</div>

## Where this comes from

| layer | author | what it brings |
| --- | --- | --- |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the ggml authors | everything else |
| [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | RaymondHuang210129 | adaptive KV streaming, on CUDA |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | stew675 | RDNA kernel work |
| [achyudh/llama.cpp](https://github.com/achyudh/llama.cpp), branch `feature/adaptive-kv-stream-rocm` | achyudh | the KV stream for RDNA 4 in ROCm/HIP, RDNA 4 kernels, MTP and n-gram drafting |
| this repository | Katalyst Nord | the 8-bit V streaming kernel, split attention, the CPU attention kernel, the copy stall fix, the measurements |

MIT, as llama.cpp. For agents and automation, start with [llms.txt](./llms.txt).
