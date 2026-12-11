# KV streaming: the cache in RAM, the pages each step needs on the GPU

When the KV cache of a long context does not fit in GPU memory, plain llama.cpp stops, or the cache spills to RAM and becomes very slow. KV streaming keeps the whole cache in host RAM and a fixed pool of pages on the GPU. A copy engine beside the compute stream moves the pages each step needs over PCIe while the GPU computes. The context is then limited by host RAM instead of GPU memory.

The stream itself is [achyudh's RDNA 4 work](https://github.com/achyudh/llama.cpp) on [RaymondHuang210129's adaptive KV streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming). This repository measures it against both ways of spilling and builds on it ([8-bit V cache](q8-v-cache.md), [split attention](split-attention.md), [the copy stall fix](copy-stall.md)).

## How it works

- **Two pools on the GPU:** one for reading the prompt (`--kv-resident-mib`, 450 MiB here) and one for writing (`--kv-resident-mib-decode`, 2420 MiB by default). VRAM use stays fixed whatever the context.
- **A page table** maps each part of the cache to RAM or to a pool slot; the attention kernels read through it.
- **A copy engine** streams the pages for the next layers while the current layer computes, and prefetches the first layers of the next step.
- **Compared with:** plain llama.cpp with the cache on the GPU (stops when it does not fit), `--no-kv-offload` (cache in RAM, attention on the CPU), and letting the GPU driver page memory to RAM (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`).

## Results by system

| system | model | largest context: plain &rarr; stream | writing at 64K: spill &rarr; stream | writing at 125K: spill &rarr; stream |
| --- | --- | --- | --- | --- |
| RX 9070 desktop | Qwen3.8 27B, MTP drafting | 48K &rarr; 250K | 5.2 &rarr; 52.8 t/s | 3.6 (CPU attention), 3.2 (driver paging) &rarr; 33.7 t/s |
| GTX 1650 laptop | Qwen3.5 4B, no drafting | 43K &rarr; 125K | 5.4 (CPU attention), 3.1 (driver paging) &rarr; 13.9 t/s | not measured &rarr; 7.0 t/s |

### RX 9070 desktop

Qwen3.8 27B (3-bit), 8-bit cache, MTP drafting. Writing speed in tokens per second:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/figures/context-dark.svg">
  <img alt="Qwen3.8 27B writing speed against context on the RX 9070. Plain llama.cpp: 43.6 tokens per second at 8K, 33.4 at 32K, 35.2 at 45K, and no more fits. Spilling to RAM: 5.2 at 64K and 3.6 at 125K with CPU attention, 3.2 at 125K with the driver paging. KV stream: 55.1 at 8K, 53.2 at 32K, 52.8 at 64K, 33.7 at 125K, 12.0 at 250K" src="../docs/figures/context-light.svg">
</picture>

| context | plain llama.cpp | spill: CPU attention | spill: driver paging | KV stream |
| --- | --- | --- | --- | --- |
| 8K | 43.6 | | | 55.1 |
| 32K | 33.4 | | | 53.2 |
| 45K | 35.2 | | | |
| 64K | does not fit | 5.2 | | 52.8 |
| 125K | does not fit | 3.6 | 3.2 | 33.7 |
| 250K | does not fit | | | 12.0 |

- **Reading** a 125K-token prompt takes 4.6 minutes with the stream (456 t/s), 6.6 minutes spilled with CPU attention (316 t/s) and 21 minutes with driver paging (101 t/s). 250K takes 12.6 minutes with the stream (330 t/s).
- **Below 48K** nothing streams. Plain is an everyday Vulkan build and the stream is this fork's HIP build, so the stream's higher writing speed there comes from the build and kernels, not from streaming. The Vulkan build reads faster at short depth (812 against 705 t/s at 8K).

Memory use with the stream (Qwen3.8 IQ3_S, q8_0 K / q4_0 V, 198 W):

| context | prompt tokens | read t/s | write t/s | code word | VRAM | host RAM |
| --- | --- | --- | --- | --- | --- | --- |
| 48K, no streaming, q8_0 V | 40,069 | 615 | 38.9 | found | 15.7 GB | 1.1 GB |
| 132K | 64,069 | 643 | 56.8 | found | 15.6 GB | 4.6 GB |
| 132K | 125,066 | 574 | 50.1 | found | 15.5 GB | 4.6 GB |
| 200K | 195,068 | 497 | 25.3 | found | 15.6 GB | 6.4 GB |

Against `--no-kv-offload` with Saluki 27B (same build, drafting and probe):

| setup | 64K read / write t/s | 125K read / write t/s | VRAM |
| --- | --- | --- | --- |
| `--no-kv-offload` | 201 / 6.4 | 176 / 5.4 | 9.3 GB |
| `--kv-stream`, 2420 MiB pool | 497 / 33.8 | 423 / 16.2 | 12.6 GB |

At 125K the stream reads 2.4x faster (5 instead of 12 minutes) and writes 3x faster. The code word was found in every run.

### GTX 1650 laptop

Qwen3.5 4B Q4_K_M, q8_0 K and V, no drafting. Writing and reading speed in tokens per second:

| context | plain: write / read | spill, CPU attention: write / read | spill, driver paging: write / read | KV stream: write / read |
| --- | --- | --- | --- | --- |
| 8K | 25.7 / 168.9 | | | 25.5 / 169.1 |
| 32K | 19.2 / 122.8 | 8.5 / 119.1 | | 19.0 / 121.3 |
| 42K | 17.4 / 110.2 | | | |
| 64K | does not fit | 5.4 / 87.1 | 3.1 / 90.0 | 13.9 / 88.0 |
| 125K | does not fit | not measured | not measured | 7.0 / 58.0 |

- **Context:** the stream reaches 2.9 times plain's largest context. Where both run, it costs at most 1.2%.
- **Writing at 64K:** 2.6 times faster than CPU attention and 4.5 times faster than driver paging.
- **Reading** is level with spilling: on this GPU reading is bound by arithmetic, not by where the cache lives.
- **Spilling at 125K** was not measured: each request would take more than 30 minutes.

## Limits

- Only models whose attention has head size 256 and 6 query heads per KV head stream (Qwen3.8 27B and models built on it). Other shapes need kernel variants that do not exist yet.
- Writing slows with depth, because more of the cache crosses PCIe for every token. [Split attention](split-attention.md) and [a larger GPU pool](gpu-pool.md) address that.

## Use it

```bash
MODEL=/path/to/model.gguf kvstream/scripts/serve-long.sh 204800 8090
python3 kvstream/bench/longctx.py 8090 125000
```

Scripts: `bench/run-gpu-test.sh`, `bench/run-nkvo.sh` and `bench/run-plain-vs-stream.sh`. More in [run.md](../run.md).
