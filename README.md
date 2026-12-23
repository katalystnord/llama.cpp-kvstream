# llama.cpp-kvstream

Long context on a consumer GPU: a llama.cpp fork that keeps the KV cache in host RAM and streams the pages each step
needs to the card. On a 16 GB AMD Radeon RX 9070 it runs a 27B model at up to 250K tokens of context, where plain
llama.cpp stops at 48K. At depth the CPU attends over part of the cache in parallel with the GPU, and the two parts
merge exactly.

Two versions, one per card maker, each on its own upstream:

| version | repository | follows | credit |
|---|---|---|---|
| AMD (ROCm, RDNA 4) | [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd) | [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | stew675 (RDNA kernels), Achyudh Ram (KV streaming on ROCm) |
| NVIDIA (CUDA) | [llama.cpp-kvstream-nvidia](https://github.com/katalystnord/llama.cpp-kvstream-nvidia) | [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | Raymond Huang (adaptive KV streaming, the original design) |

This repository holds the project page, the results and the scripts behind them. The results below were measured
up to 2026-12-11 on the versions of that time (AMD: tag `v1-2026-12-11`); new measurements are to follow.

> Scope. These are forks of llama.cpp. They are not a new inference engine and
> not a serving gateway. The numbers in the results tables have their logs in `kvstream/results/` and their scripts in `kvstream/bench/`. Where
> something does not help, it says so.

Project site: <https://katalystnord.github.io/llama.cpp-kvstream/>

## Ideas and results by system

Each idea has its own page with the same layout: what it is, how it works, results on each tested system, limits,
and how to use it. The headline result per system:

| idea | RX 9070 desktop (16 GB, ROCm) | GTX 1650 laptop (4 GB, CUDA) |
| --- | --- | --- |
| [KV streaming](kvstream/ideas/kv-streaming.md): the cache in RAM, pages streamed to the GPU | context 48K &rarr; 250K; at 125K 9 to 10x faster writing than spilling to RAM | context 43K &rarr; 125K; at 64K 2.6 to 4.5x faster writing than spilling to RAM |
| [8-bit V cache](kvstream/ideas/q8-v-cache.md) in the streaming kernel | long context usable for coding; 8 to 35% slower than 4-bit V | not measured |
| [A larger GPU pool](kvstream/ideas/gpu-pool.md) for models with small weights | Saluki 27B at 125K: 16.2 &rarr; 30.2 t/s (+86%) | not measured |
| [Split attention](kvstream/ideas/split-attention.md): CPU and GPU over one cache | Saluki 27B at 150K: 8.9 &rarr; 11.3 t/s at a fixed share (+27%), 11.0 with auto (+24%) | Qwen3.5 4B at 125K: 7.0 &rarr; 8.3 t/s (+19%) |
| [CPU attention kernel](kvstream/ideas/cpu-attention.md) for the split | 2 to 2.3x faster on the CPU | ported, not measured on its own |
| [Read once, ask later](kvstream/ideas/read-once.md): the read document saved to disk | 125K document: 212 s to read, 4.6 s to restore and answer | 125K document: 36 min to read, 28 s to restore and answer |
| [Copy stall fix](kvstream/ideas/copy-stall.md) | deep reads that stalled 7 of 11 times: 6 of 6 clean | does not apply (a ROCm queue deadlock) |


"Not measured" means no run on that system yet. The systems, and the models used on each, are described in
[kvstream/systems.md](kvstream/systems.md). Numbers are comparable within a row of an idea's table (the idea off
against on, on one system), not across systems.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="kvstream/docs/figures/context-dark.svg">
  <img alt="Qwen3.8 27B writing speed against context on the RX 9070. Plain llama.cpp: 43.6 tokens per second at 8K, 33.4 at 32K, 35.2 at 45K, and no more fits. Spilling to RAM: 5.2 at 64K and 3.6 at 125K with CPU attention, 3.2 at 125K with the driver paging. KV stream: 55.1 at 8K, 53.2 at 32K, 52.8 at 64K, 33.7 at 125K, 12.0 at 250K" src="kvstream/docs/figures/context-light.svg">
</picture>

## Quick start

In [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd) at tag `v1-2026-12-11`, on Linux with ROCm and an RDNA 4 GPU (gfx1201):

```bash
UI_DIST=/path/to/llama.cpp/build/tools/ui/dist kvstream/scripts/build-rocm.sh   # HIP build into build-hip/
MODEL=/path/to/Qwen3.8-27B.gguf kvstream/scripts/serve-long.sh 204800 8090
LLAMA_KV_SPLIT=auto MODEL=... kvstream/scripts/serve-long.sh 163840 8090   # with split attention
python3 kvstream/bench/longctx.py 8090 125000                    # the long-context probe
```

On NVIDIA, the ideas run in RaymondHuang's CUDA streaming fork with the patches in `kvstream/cuda/patches/`. Both
paths, every option and the bench scripts: [kvstream/run.md](kvstream/run.md).

## What it does not do

- Only models whose attention has head size 256 and 6 query heads per KV head stream (Qwen3.8 27B and models built on
  it). Other shapes need kernel variants that do not exist yet.
- The AMD version's GPU code is HIP, tested on Linux with ROCm (7.1, 7.2 and 10.2) and RDNA 4 GPUs.
- The AMD version measured here is based on llama.cpp from 2026-10-21.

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
| this repository | David Sandquist, Katalyst Nord | the 8-bit V streaming kernel, split attention, the CPU attention kernel, the copy stall fix, the measurements |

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
