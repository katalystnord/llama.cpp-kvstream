# llama.cpp-kvstream

Long context on a graphics card with little memory. The KV cache, the part of a model that grows with the conversation,
stays in normal RAM, and the pages each step needs are streamed to the card. Nothing is left out: the model still attends
the whole context.

On a 16 GB AMD Radeon RX 9070, a 27B model runs at up to 250K tokens of context. Plain llama.cpp stops at 48K there.

These are forks of [llama.cpp](https://github.com/ggml-org/llama.cpp), one per card maker, each following its own
upstream. Project site: <https://katalystnord.github.io/llama.cpp-kvstream/>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="kvstream/docs/figures/context-dark.svg">
  <img alt="Qwen3.8 27B writing speed against context on the RX 9070. Plain llama.cpp: 43.6 tokens per second at 8K, 33.4 at 32K, 35.2 at 45K, and no more fits. Spilling to RAM: 5.2 at 64K and 3.6 at 125K with CPU attention, 3.2 at 125K with the driver paging. KV stream: 55.1 at 8K, 53.2 at 32K, 52.8 at 64K, 33.7 at 125K, 12.0 at 250K" src="kvstream/docs/figures/context-light.svg">
</picture>

| | RX 9070 desktop, 16 GB | GTX 1650 laptop, 4 GB |
|---|---|---|
| longest context | 48K &rarr; 250K | 43K &rarr; 125K |
| writing, against spilling the cache to RAM | 9 to 10x faster at 125K | 2.6 to 4.5x faster at 64K |

## What it costs

- Writing slows down with depth, because more of the cache crosses the bus for every token: 55 tokens per second at 8K,
  34 at 125K, 12 at 250K on the RX 9070.
- Reading a long document takes time: 212 seconds for 125K tokens on the RX 9070, 36 minutes on the laptop. It can be
  [saved to disk](kvstream/ideas/read-once.md) and asked again in seconds.
- While the whole context fits on the card, there is nothing to gain. Use plain llama.cpp, or the upstream forks.

## Try it

- AMD: build and run as described in [kvstream/run.md](kvstream/run.md#on-rocm), at tag `v1-2026-12-11`, the version
  measured here.
- NVIDIA: [kvstream/run.md](kvstream/run.md#on-cuda-raymondhuangs-fork-with-patches).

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
| [Split attention](kvstream/ideas/split-attention.md): the CPU attends the oldest part of the cache where it lies, the card the rest, and the parts merge exactly | Saluki 27B at 150K: 8.9 &rarr; 11.3 t/s with a fixed share (+27%), 11.0 with the automatic one (+24%) | Qwen3.5 4B at 125K: 7.0 &rarr; 8.3 t/s (+19%) |
| [CPU attention kernel](kvstream/ideas/cpu-attention.md) for the split | 2 to 2.3x faster on the CPU | ported, not measured on its own |
| [A larger GPU pool](kvstream/ideas/gpu-pool.md) for models with small weights | Saluki 27B at 125K: 16.2 &rarr; 30.2 t/s (+86%) | not measured |
| [8-bit V cache](kvstream/ideas/q8-v-cache.md) | long context usable for coding; 8 to 35% slower than 4-bit V | not measured |
| [Read once, ask later](kvstream/ideas/read-once.md) | 125K document: 212 s to read, 4.6 s to restore and answer | 36 min to read, 28 s to restore and answer |

## What does not help

- Split attention together with drafting: no gain.
- Split attention where the whole context is on the card: nothing streams, so nothing is split.

## What was measured, and when

The results are from December 2026, on the versions of that time: AMD tag `v1-2026-12-11`, and Raymond Huang's
`bcf1a81d6` with [six patches](kvstream/cuda/patches/). The current versions follow their upstreams and have not been
measured yet. Compare numbers within a row, not between the two computers: models and settings differ
([kvstream/systems.md](kvstream/systems.md)). Every number has its log in `kvstream/results/` and its script in
`kvstream/bench/`.

## Models

On the RX 9070 desktop (the laptop runs Qwen3.5 4B Q4_K_M; see [kvstream/systems.md](kvstream/systems.md)):

| name here | file | from | built on |
|---|---|---|---|
| Qwen3.8 27B | `Qwen3.8-27B-UD-IQ3_S.gguf`, 12.0 GB, 3-bit, with the MTP head used for drafting | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Saluki 27B | `Underdog-Saluki-27B-1.0-IQ2-mix.gguf`, 7.9 GB, 2-bit, and `mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf` for vision | [ConwayResearch/Underdog-Saluki-27B-1.0](https://huggingface.co/ConwayResearch/Underdog-Saluki-27B-1.0) | [ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), from Qwen3.8 27B |

Both have the attention shape the streaming kernels take (16 attention layers with 4 KV heads of 256, 6 query heads
per KV head), so both stream. The files measured are these downloads: the Qwen3.8 file has the published SHA-256,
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
