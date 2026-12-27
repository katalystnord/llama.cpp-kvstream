# llama.cpp-kvstream

Long context on a graphics card with little memory. The KV cache, the part of a model that grows with the conversation,
stays in normal RAM, and the pages each step needs are streamed to the card. Nothing is left out: the model still attends
the whole context.

On one 16 GB AMD Radeon RX 9070, a 27B model (3-bit) runs with a 256K context window, using kv-stream. Without streaming, 80K fits.

These are forks of [llama.cpp](https://github.com/ggml-org/llama.cpp), one per card maker, each following its own
upstream. Project site: <https://katalystnord.github.io/llama.cpp-kvstream/>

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

## Writing speed against window size

Each window is filled almost completely, then 200 tokens are written. One fixed setting per method for every size, no
drafting. Standard llama.cpp keeps everything on the card while it fits, and moves part of the model to normal RAM when it
no longer does. Measured on 2026-12-27, one run per point: [settings and raw numbers](kvstream/bench/windows/README.md).

### 16 GB AMD card

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="kvstream/docs/figures/windows-rx9070-dark.svg">
  <img alt="Writing speed in tokens per second against context window size, Qwen3.8 27B on the 16 GB RX 9070; without streaming the card is full after 80K. kv-stream: 38.0 at 16K, 36.2 at 32K, 30.8 at 64K, 24.8 at 80K, 17.6 at 96K, 11.2 at 128K, 6.4 at 192K, 4.5 at 256K. kv-window: 37.2 at 16K, 30.0 at 32K, 20.8 at 64K, 16.1 at 80K, 12.7 at 96K, 9.1 at 128K, 5.9 at 192K, 4.3 at 256K. standard llama.cpp: 29.2 at 16K, 30.1 at 32K, 28.0 at 64K, 27.2 at 80K, 12.8 at 96K, 8.7 at 128K, 4.3 at 192K, 2.3 at 256K" src="kvstream/docs/figures/windows-rx9070-light.svg">
</picture>

| window | standard llama.cpp | kv-window | kv-stream | kv-stream against standard | kv-stream against kv-window |
|---|---|---|---|---|---|
| 16K | 29.2 | 37.2 | 38.0 | 30% faster | 2% faster |
| 32K | 30.1 | 30.0 | 36.2 | 21% faster | 21% faster |
| 64K | 28.0 | 20.8 | 30.8 | 10% faster | 48% faster |
| 80K | 27.2 | 16.1 | 24.8 | 9% slower | 54% faster |
| 96K | 12.8 | 12.7 | 17.6 | 37% faster | 38% faster |
| 128K | 8.7 | 9.1 | 11.2 | 28% faster | 23% faster |
| 192K | 4.3 | 5.9 | 6.4 | 50% faster | 10% faster |
| 256K | 2.3 | 4.3 | 4.5 | 97% faster | 6% faster |

- **Against standard llama.cpp:** as long as everything fits on the card, there is no need to stream. From 96K on kv-stream
  is 28 to 97% faster. The lead up to 64K is mostly not from streaming: standard is the official Vulkan build, the other two
  run on stew675's ROCm code, which is faster on this card.
- **Against kv-window:** with about the same card memory, kv-stream is ahead at every size, most from 64K to 96K. At 16K, and from
  192K on, the two are close: at the long end almost the whole cache has to cross the bus with either of them.

### 4 GB NVIDIA laptop card

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="kvstream/docs/figures/windows-gtx1650-dark.svg">
  <img alt="Writing speed in tokens per second against context window size, Qwen3.5 4B on a 4 GB GTX 1650; without streaming the card is full after 40K. kv-stream: 22.8 at 16K, 18.8 at 32K, 17.3 at 40K, 15.9 at 48K, 13.6 at 64K, 10.3 at 96K, 6.8 at 128K. standard llama.cpp: 24.3 at 16K, 19.9 at 32K, 18.1 at 40K, 16.2 at 48K, 11.3 at 64K, 6.2 at 96K, 4.3 at 128K" src="kvstream/docs/figures/windows-gtx1650-light.svg">
</picture>

| window | standard llama.cpp | kv-stream | kv-stream against standard |
|---|---|---|---|
| 16K | 24.3 | 22.8 | 6% slower |
| 32K | 19.9 | 18.8 | 6% slower |
| 40K | 18.1 | 17.3 | 4% slower |
| 48K | 16.2 | 15.9 | 2% slower |
| 64K | 11.3 | 13.6 | 20% faster |
| 96K | 6.2 | 10.3 | 66% faster |
| 128K | 4.3 | 6.8 | 61% faster |

Up to 48K kv-stream gains nothing here and is slightly slower. From 64K on it is 20 to 66% faster. kv-window is not part of
this fork, so it is not in this graph.

## How it compares

There is more than one way to keep a long cache in normal RAM. This is how we see two of them on 2026-12-25. Both are
being worked on, so it may change soon.

| | kv-stream | kv-window |
|---|---|---|
| where to get it | NVIDIA: [Raymond Huang's fork](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming), where the design comes from, and [ours](https://github.com/katalystnord/llama.cpp-kvstream-nvidia) on top of it. AMD: [our version](https://github.com/katalystnord/llama.cpp-kvstream-amd) | an alternative for AMD, built into [stew675's llama.cpp](https://github.com/stew675/llama-cpp-rdna-boosts) (`--kv-window`) |
| good at | writing speed for its card memory, most from 64K to 96K in our tests; card memory for the cache is a budget you set | works with any model, Qwen4 included; nothing extra to build on top of that release; can choose its own size (`auto`); reads a long text slightly faster |
| limits today | experimental; only models with attention heads of size 256; on AMD it does not work with Qwen4 yet; a separate fork | in our tests writing slowed down more on long texts, and with drafting its card memory grew with the text |
| what comes next | an optional faster mode that streams only the pages the model pays most attention to. It is less exact: in early tests it found 4 to 6 of 6 facts, where full streaming found all 6 | stew675 develops it, and new versions come often: see the [releases](https://github.com/stew675/llama-cpp-rdna-boosts/releases) for what is new since r630, the version tested here |

### On an AMD card

Qwen3.8 27B (3-bit), 98K window, paired by the card memory they use. Writing speed in tokens per second:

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

- **The context fits.** Without streaming, Qwen3.8 27B holds an 80K window on this card with standard llama.cpp and writes
  27 tokens per second with the window full.
- **Another model fits better.** Qwen4 35B-A3B, a mixture-of-experts model with part of its weights in RAM, holds 240K
  tokens on the same card without streaming and writes 44 tokens per second there.

## Try it

- AMD: [how to build and run](kvstream/run.md#on-rocm), at tag `v2-2026-12-25`, the version measured here.
- NVIDIA: [how to run](kvstream/run.md#on-cuda-raymondhuangs-fork-with-patches).

```bash
# AMD, in llama.cpp-kvstream-amd at tag v2-2026-12-25: a 256K window on a 16 GB card, with the small ring
LLAMA_KV_STREAM_WAVE=24,4 llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -c 262144 -np 1 -ngl 99 -fa on \
  -ctk q8_0 -ctv q4_0 -b 2048 -ub 512 --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1200
```

## On top of streaming

Each has its own page: what it is, how it works, results with their date, limits, how to use it.

- [Split attention](kvstream/ideas/split-attention.md): the CPU attends the oldest part of the cache where it lies, the card the
  rest, and the parts merge exactly
- [CPU attention kernel](kvstream/ideas/cpu-attention.md) for the split
- [A larger GPU pool](kvstream/ideas/gpu-pool.md) for models with small weights
- [8-bit V cache](kvstream/ideas/q8-v-cache.md)
- [Read once, ask later](kvstream/ideas/read-once.md): save a long document's cache to disk and ask again in seconds

## What does not help

- Split attention together with drafting: no gain.
- Split attention where the whole context is on the card: nothing streams, so nothing is split.

## What was measured, and when

The window size graphs are from 2026-12-27, with the same builds and official llama.cpp b13713 as the standard. The other AMD
numbers on this page are from 2026-12-25: stew675's release r630 (`v20-9c6a37dab-r630`), kv-window without any change
of ours, kv-stream as our branch on the same release. AMD Radeon RX 9070 16 GB, Ryzen 9 5900X, 64 GB DDR4, PCIe 4.0 x16,
ROCm 10.2, with the desktop running on the same card. Greedy, 200 tokens written at each depth, 8-bit K and 4-bit V
cache. The pairs without drafting are averages of two or three runs that agree within 1%; the 256K rows are one run each.
Card memory is what the server uses, without the desktop. It is one computer: on another the numbers will differ.

The other laptop numbers are from 2026-12-23: Raymond Huang's V3.3 with our patches, 8-bit K and V cache, GTX 1650 Max-Q 4 GB,
Core i7-9750H, 32 GB. Do not compare them with the desktop: the models and settings differ.

Every number is in `kvstream/results/`, and the scripts are in `kvstream/bench/`. Earlier results are on the page of [tested systems](kvstream/systems.md) and on the page of each idea.

## Models

On the RX 9070 desktop (the laptop runs Qwen3.5 4B Q4_K_M; see [kvstream/systems.md](kvstream/systems.md)):

| name here | file | from | built on |
|---|---|---|---|
| Qwen3.8 27B, 3-bit, on this page | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, 12.1 GB, with the MTP head used for drafting | [ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Qwen3.8 27B, earlier results | `Qwen3.8-27B-UD-IQ3_S.gguf`, 12.0 GB, 3-bit, with the MTP head used for drafting | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Saluki 27B | `Underdog-Saluki-27B-1.0-IQ2-mix.gguf`, 7.9 GB, 2-bit, and `mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf` for vision | [ConwayResearch/Underdog-Saluki-27B-1.0](https://huggingface.co/ConwayResearch/Underdog-Saluki-27B-1.0) | [ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), from Qwen3.8 27B |

All have the attention shape the streaming kernels take (16 attention layers with 4 KV heads of 256, 6 query heads
per KV head), so all stream. The files measured are these downloads: the `UD-IQ3_S` file has the published SHA-256,
the Saluki model file the published size and its vision projector the published SHA-256.

## Where this comes from

| layer | author | what it brings |
|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the ggml authors | everything else |
| [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | RaymondHuang210129 | adaptive KV streaming, on CUDA |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | stew675 | RDNA kernel work |
| [achyudh/llama.cpp](https://github.com/achyudh/llama.cpp), branch `feature/adaptive-kv-stream-rocm` | achyudh | the KV stream for RDNA4 in ROCm/HIP, RDNA4 kernels, MTP and n-gram drafting; its README is kept as [README-kvstream-fork.md](https://github.com/katalystnord/llama.cpp-kvstream-amd/blob/v1-2026-12-11/README-kvstream-fork.md) |
| this repository | David Sandquist, Katalyst Nord | the 8-bit V streaming kernel, split attention, the CPU attention kernel, the measurements |

The AMD version started from achyudh's branch at b540a4b9b (2026-10-22). Thanks also to raffidahmad for the Windows
build recipe and to u/bottlestreet3d on Reddit for the report of Qwen3.8 at 262K on an RX 9070 XT.

Not related: [microsoft/KVstream](https://github.com/microsoft/KVstream) is an HTTP gateway in front of Foundry Local
(admission control, port discovery); it holds no KV cache. This repository works inside the engine.

## Repository

| | |
|---|---|
| [`kvstream/README.md`](kvstream/README.md) | the ideas and their results by system |
| [`kvstream/ideas/`](kvstream/ideas/) | one page per idea |
| [`kvstream/systems.md`](kvstream/systems.md) | the tested systems and models |
| [`kvstream/run.md`](kvstream/run.md) | build, run, the probe, the bench scripts, the CUDA patches |
| `kvstream/results/` | the raw logs behind every number, one folder per tested system |
| `kvstream/docs/figures/` | the figures and `data.json`, which names the log of each number (`kvstream/scripts/make-figures.py` redraws them) |
| `kvstream/site/` | the project site, built from these pages |

## License

MIT, as llama.cpp ([LICENSE](LICENSE)).
