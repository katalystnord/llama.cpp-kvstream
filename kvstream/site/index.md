---
title: "Long context on a consumer GPU"
description: "A llama.cpp fork that keeps the KV cache in host RAM and streams the pages each step needs to the GPU: a 27B model with a 256K context window on one 16 GB card. Each idea with its results on each tested system."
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
  <div class="hero-stat"><b>256K</b><span>context window for a 27B model (3-bit) on one 16 GB RX 9070, with 240K tokens really read; 64K fits without streaming</span></div>
  <div class="hero-stat"><b>128K</b><span>context window for a 35B model (4-bit) on a 4 GB laptop card, with 90K tokens really read</span></div>
  <div class="hero-stat"><b>6 of 6</b><span>facts found again in a text of 240K tokens</span></div>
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
| tested models | Qwen3.8 27B, Qwen3.6 35B-A3B | Qwen3.5 4B, Qwen3.6 35B-A3B |
| follows | [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) |

The model file still has to fit on the card with some room to spare; only the cache moves out. The cache takes normal
RAM instead.

The models need attention heads of size 256: Qwen3.8 27B (6 query heads per KV head) and Qwen3.6 35B-A3B (8) are tested.
Models with other head sizes (gpt-oss, Mistral Small 3.x) do not stream.

## How it compares

There is more than one way to keep a long cache in normal RAM. This is how we see two of them on 2026-12-25. Both are
being worked on, so it may change soon.

| | kv-stream | kv-window |
|---|---|---|
| where to get it | NVIDIA: [Raymond Huang's fork](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming), where the design comes from, and [ours](https://github.com/katalystnord/llama.cpp-kvstream-nvidia) on top of it. AMD: [our version](https://github.com/katalystnord/llama.cpp-kvstream-amd) | an alternative for AMD, built into [stew675's llama.cpp](https://github.com/stew675/llama-cpp-rdna-boosts) (`--kv-window`) |
| good at | writing speed for its card memory, from about 64K tokens on in our tests; card memory for the cache is a budget you set | works with any model, Qwen4 included; nothing extra to build on top of that release; can choose its own size (`auto`); reads a long text slightly faster |
| limits today | experimental; only models with attention heads of size 256; on AMD it does not work with Qwen4 yet; a separate fork | in our tests writing slowed down more on long texts, and with drafting its card memory grew with the text |
| what comes next | an optional faster mode that streams only the pages the model pays most attention to. It is less exact: in early tests it found 4 to 6 of 6 facts, where full streaming found all 6 | stew675 develops it, and new versions come often: see the [releases](https://github.com/stew675/llama-cpp-rdna-boosts/releases) for what is new since r630, the version tested here |

### On an AMD card

<figure class="figure">
  <img src="./assets/figures/speed-context-dark.svg" alt="Qwen3.8 27B writing speed on the RX 9070 as the context fills, in tokens per second. No streaming: 37.0 at 16K tokens, 32.3 at 64K, and it does not go further. kv-stream: 36.1 at 32K, 33.8 at 64K, 30.8 at 90K, 12.4 at 120K, 5.0 at 240K. kv-window: 35.4, 28.7, 22.8, 10.2 and 4.7">
</figure>

Without streaming an 80K window no longer fitted on this card. The lines have a gap where the window changes: up to 90K tokens
the window is 98K and both use 12.8 GiB of card memory; beyond that it is 256K, which leaves less of the card for the
cache (kv-stream 12.5 GiB, kv-window 12.9 GiB). So part of the drop there comes from the larger window, not from the
longer text.

The same model (3-bit) in the 98K window, paired by the card memory they use. Writing speed in tokens per second:

| card memory | setup | 32K read | 64K read | 90K read |
|---|---|---|---|---|
| 12.2 GiB | kv-stream 600 | 35.4 | 21.2 | 13.5 |
| 12.0 GiB | kv-window 4,096 | 29.0 | 18.1 | 12.7 |
| 12.4 GiB | kv-stream 1200 | 36.2 | 32.8 | 20.7 |
| 12.5 GiB | kv-window 24,576 | 32.9 | 26.8 | 16.4 |
| 12.8 GiB | kv-stream 1600 | 36.1 | 33.8 | 30.8 |
| 12.8 GiB | kv-window 40,960 | 35.4 | 28.7 | 22.8 |

At the smallest size the two are about even. With a little more memory kv-stream writes 18 to 22% faster after 64K
tokens and 26 to 35% faster after 90K. kv-window reads a long text slightly faster (about 770 against 740 tokens per
second between 64K and 90K).

With drafting on, after 90K tokens and writing the same text: kv-stream 53.7 tokens per second at 13.0 GiB, kv-window
36.1 at 13.1 GiB.

### A 256K window on one 16 GB AMD card

240K tokens read, then written on from there. Reading them takes 6 to 7 minutes. Drafting guesses several
tokens ahead with a small extra head of the model, and needs card memory of its own.

| setup | card memory | writing after 120K | writing after 240K | facts found in the 240K |
|---|---|---|---|---|
| kv-stream, small ring 1200 | 12.5 GiB | 12.4 | 5.0 | 6 of 6 |
| kv-window 12,288 | 12.9 GiB | 10.2 | 4.7 | 6 of 6 |
| kv-stream, small ring 900, drafting on | 13.2 GiB | not measured | 15.4 | 6 of 6 |
| kv-window 8,192, drafting on | did not fit: it grew while reading and was stopped | | | |

### On an NVIDIA laptop

kv-stream on a GTX 1650 Max-Q with 4 GB, measured on 2026-12-23, one run each, no drafting. Qwen3.6 35B-A3B runs with
its experts on the CPU.

| model | window | setup | card memory | tokens read | reading | writing |
|---|---|---|---|---|---|---|
| Qwen3.5 4B | 64K | kv-stream | 3.3 GiB | 60K | 91.8 | 14.2 |
| Qwen3.6 35B-A3B | 128K | kv-stream | 2.6 GiB | 90K | 38.8 | 9.1 |
| Qwen3.6 35B-A3B | 96K | no streaming | 3.3 GiB | 90K | 42.6 | 10.0 |
| Qwen3.6 35B-A3B | 128K | no streaming | does not start | | | |

## What it costs

- Writing slows down with depth, because more of the cache crosses the bus for every token. After 240K tokens it is 15
  tokens per second with drafting and 5 without: fine for questions about a very long text, slow for a conversation.
- The model is a 3-bit version of a 27B model; a larger file leaves no room on a 16 GB card.
- The cache takes normal RAM: about 7 GB for Qwen3.8 27B at 256K tokens with the cache types used here.
- The 4-bit V cache changes the model's answers a little: against a 16-bit cache the first choice of the next token is
  the same 99.1% of the time (measured on 8K texts). Streaming itself adds nothing to that: 99.1% with and without.

## When you do not need it

- **The context fits.** Without streaming, Qwen3.8 27B holds a 64K window on this card and writes 32 tokens per second
  with the window full.
- **Another model fits better.** Qwen4 35B-A3B, a mixture-of-experts model with part of its weights in RAM, holds 240K
  tokens on the same card without streaming and writes 44 tokens per second there.

## Try it

- AMD: [how to build and run](./run.html#on-rocm), at tag `v2-2026-12-25`, the version measured here.
- NVIDIA: [how to run](./run.html#on-cuda-raymondhuangs-fork-with-patches).

```bash
# AMD, in llama.cpp-kvstream-amd at tag v2-2026-12-25: a 256K window on a 16 GB card, with the small ring
LLAMA_KV_STREAM_WAVE=24,4 llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -c 262144 -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q4_0 -b 2048 -ub 512 --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1200
```

## On top of streaming

Each has its own page: what it is, how it works, results with their date, limits, how to use it.

- [Split attention](./ideas/split-attention.html): the CPU attends the oldest part of the cache where it lies, the card the
  rest, and the parts merge exactly
- [CPU attention kernel](./ideas/cpu-attention.html) for the split
- [A larger GPU pool](./ideas/gpu-pool.html) for models with small weights
- [8-bit V cache](./ideas/q8-v-cache.html)
- [Read once, ask later](./ideas/read-once.html): save a long document's cache to disk and ask again in seconds

## What does not help

- Split attention together with drafting: no gain.
- Split attention where the whole context is on the card: nothing streams, so nothing is split.

## What was measured, and when

The AMD numbers on this page are from 2026-12-25: stew675's release r630 (`v20-9c6a37dab-r630`), kv-window without any change
of ours, kv-stream as our branch on the same release. AMD Radeon RX 9070 16 GB, Ryzen 9 5900X, 64 GB DDR4, PCIe 4.0 x16,
ROCm 10.2, with the desktop running on the same card. Greedy, 200 tokens written at each depth, 8-bit K and 4-bit V
cache. The pairs without drafting are averages of two or three runs that agree within 1%; the 256K rows are one run each.
Card memory is what the server uses, without the desktop. It is one computer: on another the numbers will differ.

The laptop numbers are from 2026-12-23: Raymond Huang's V3.3 with our patches, 8-bit K and V cache, GTX 1650 Max-Q 4 GB,
Core i7-9750H, 32 GB. Do not compare them with the desktop: the models and settings differ.

Every number is in `kvstream/results/`, and the scripts are in `kvstream/bench/`. Earlier results are on the page of [tested systems](./systems.html) and on the page of each idea.

## Where this comes from

| layer | author | what it brings |
| --- | --- | --- |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the ggml authors | everything else |
| [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | RaymondHuang210129 | adaptive KV streaming, on CUDA |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | stew675 | RDNA kernel work |
| [achyudh/llama.cpp](https://github.com/achyudh/llama.cpp), branch `feature/adaptive-kv-stream-rocm` | achyudh | the KV stream for RDNA 4 in ROCm/HIP, RDNA 4 kernels, MTP and n-gram drafting |
| this repository | Katalyst Nord | the 8-bit V streaming kernel, split attention, the CPU attention kernel, the measurements |

MIT, as llama.cpp. For agents and automation, start with [llms.txt](./llms.txt).
