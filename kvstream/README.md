# kvstream: the ideas, their results on each tested system, and how to run them

The page, the results and the scripts of the kv-stream project live in this folder. Each idea has its own page with the same layout: what it is, how it works, results by system, limits, and how to use it. The code is in two other repositories: [AMD](https://github.com/katalystnord/llama.cpp-kvstream-amd) and [NVIDIA](https://github.com/katalystnord/llama.cpp-kvstream-nvidia).

## Ideas and results by system

The headline result of each idea on each tested system. Details, models and settings are on each idea's page; the systems are described in [systems.md](systems.md).

| idea | RX 9070 desktop (16 GB, ROCm) | GTX 1650 laptop (4 GB, CUDA) |
| --- | --- | --- |
| [KV streaming](ideas/kv-streaming.md): the cache in RAM, pages streamed to the GPU | context 48K &rarr; 250K; at 125K 9 to 10x faster writing than spilling to RAM | context 43K &rarr; 125K; at 64K 2.6 to 4.5x faster writing than spilling to RAM |
| [8-bit V cache](ideas/q8-v-cache.md) in the streaming kernel | long context usable for coding; 8 to 35% slower than 4-bit V | not measured |
| [A larger GPU pool](ideas/gpu-pool.md) for models with small weights | Saluki 27B at 125K: 16.2 &rarr; 30.2 t/s (+86%) | not measured |
| [Split attention](ideas/split-attention.md): CPU and GPU over one cache | Saluki 27B at 150K: 8.9 &rarr; 11.3 t/s at a fixed share (+27%), 11.0 with auto (+24%) | Qwen3.5 4B at 125K: 7.0 &rarr; 8.3 t/s (+19%) |
| [CPU attention kernel](ideas/cpu-attention.md) for the split | 2 to 2.3x faster on the CPU | ported, not measured on its own |
| [Read once, ask later](ideas/read-once.md): the read document saved to disk | 125K document: 212 s to read, 4.6 s to restore and answer | 125K document: 36 min to read, 28 s to restore and answer |
| [Copy stall fix](ideas/copy-stall.md) | deep reads that stalled 7 of 11 times: 6 of 6 clean | does not apply (a ROCm queue deadlock) |

"Not measured" means no run on that system yet, not a failure. A new system adds a column here, a row in [systems.md](systems.md), and a row in each idea's results table.

## Pages

| page | contents |
| --- | --- |
| [systems.md](systems.md) | the tested systems, the models used on each, and where their logs are |
| [run.md](run.md) | build, run, the long-context probe, the bench scripts, and the CUDA patches |
| `ideas/` | one page per idea |
| `bench/` | the probe (`longctx.py`), the save/restore test, and the run script behind every table |
| `results/` | the raw logs, one folder per system |
| `cuda/` | patches that bring the ideas to RaymondHuang's CUDA streaming fork |
| `docs/figures/` | the figures and `data.json`, which names the log behind each number |

## Open

- Split attention with speculative decoding: the CPU part is bound by arithmetic there and would need to be 2 to 3x faster.
- A larger prefill pool (`--kv-resident-mib`, now 450) for models with small weights: reading is the slow part at depth.
- Port the RDNA 4 prompt kernel to Q8_0 V.
- Kernel variants for other attention shapes (head 128 with 4 query heads per KV head; head 256 with 8 to 16).
- Measure the current versions, which follow their upstreams: the results here are from December.
- More systems, and the ideas not yet measured on the laptop.
