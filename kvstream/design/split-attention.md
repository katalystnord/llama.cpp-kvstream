
# Split attention: the CPU and the GPU over one KV cache

When a long context streams from RAM, most of the KV cache crosses PCIe for every token the model writes, and the link becomes the limit. Meanwhile the CPU sits next to that same memory with little to do. Split attention gives it part of the work: the CPU attends over the oldest pages in place in RAM, the GPU attends over the rest, and the GPU merges the two results exactly. Less data crosses the link, and both processors work at once.

## Why the result is exact

Attention over a set of pages gives, for each query row and head, an output vector `o` and its log-sum-exp `l`. Results over two disjoint sets of pages combine exactly:

```
o = (e^l1 * o1 + e^l2 * o2) / (e^l1 + e^l2)
l = log(e^l1 + e^l2)
```

This is the same combine step that flash-decoding uses to split work across GPU blocks. Nothing is approximated, so there is no quality trade-off to evaluate. On the GPU, the merged result of a GPU part and a CPU part is within 3.3e-4 of the CPU's full result for a q8_0 cache, which is the ordinary difference between the two devices' kernels (`tests/test-fa-lse`).

In practice, greedy test answers were identical word for word with and without the split. Over long answers the wording can drift where two tokens are almost tied, as it does after any kernel change.

## Why it can pay

Measured on an RX 9070 desktop (Ryzen 9 5900X, dual-channel DDR4-3200, PCIe 4.0):

- **The PCIe route** carries about 24 GB/s of cache to the GPU while the model writes at depth.
- **The CPU route** reads the cache straight from RAM. For its share only the query goes to the CPU and a partial output plus its log-sum-exp come back: about 0.4 MB per token for all 16 attention layers, instead of gigabytes.
- **The shared limit** is the memory itself: the GPU's PCIe reads are DMA from the same DDR4 as the CPU's reads. Dual-channel DDR4-3200 peaks at about 51 GB/s, so the two routes together cannot double the speed.

Measured with both routes running at once (Saluki 27B at 150K, the CPU kernel alone beside an active stream):

| | stream writing | CPU attention, one 256K-cell layer pass |
| --- | --- | --- |
| each alone | 8.9 t/s (24 GB/s over PCIe) | 29 ms (19.6 GB/s) |
| both at once | 7.8 t/s (21 GB/s) | 40 to 42 ms (13.9 GB/s) |

The routes slow each other down, but together they move about 35 GB/s against 24 for the stream alone. That predicted a gain of about 1.45x before the split was built.

## How it works

Set `LLAMA_KV_SPLIT` to `auto` or to a fixed share such as `0.3`. It is off when unset.

1. For each decode batch, the stream hands the CPU the oldest pages that are not resident on the GPU, up to the chosen share of the pages that would otherwise stream. Those pages are not copied; the GPU's page table starts after them.
2. The GPU's paged decode kernel copies the query to shared host memory and raises a flag, attends over its own pages with log-sum-exp output, waits for the CPU's flag, and merges.
3. A CPU worker thread waits for each layer's query, runs ggml's CPU flash attention over its block of pages where they lie in the host store, and raises its flag.
4. A backend that cannot merge refuses the operation, and the stream then turns the split off with a warning.

`LLAMA_KV_SPLIT_THREADS` sets the number of CPU threads (default 8).

### Choosing the share: auto

`auto` starts with no split and raises the CPU's share in steps of 0.1, keeping each step only while the time per token falls. If the first step does not pay, it tries 0.2 once, because a small share may not cover the split's fixed cost per batch. For Saluki at 150K it settles at 0.3 (106 &rarr; 83 ms per token).

## The CPU kernel

ggml's CPU flash attention was written for correctness tests, not for this hot path. These changes made it 2 to 2.3x faster for the split:

| step | CPU alone, 1 / 5 query tokens | Saluki 150K, no drafting | Qwen3.8 125K, MTP drafting |
| --- | --- | --- | --- |
| first split | 15 / 4.5 GB/s | 10.1 t/s (share 0.2) | |
| whole rows per work item | 19.6 / 4.5 GB/s | 11.4 t/s (0.3) | 15.9 t/s at 0.2 (33.8 without) |
| blocks of 16 rows | 25 / 7.3 GB/s | 11.5 t/s (0.3) | 31.7 t/s at 0.1 |
| batched q8_0 scores, vector exp | 27 to 36 / 8.3 to 9.9 GB/s | 11.3 t/s (0.3), 11.7 (0.4) | 23.1 t/s at 0.3 (32.6 without) |

- **Grouped-query path:** one work item serves all 6 query heads that share a KV head, so each K/V row is read and converted once.
- **Whole rows:** the host store interleaves the 4 KV heads in each row, so a work item reads whole rows rather than a quarter of each.
- **Blocks:** scores for 16 cells at a time, then one softmax step, with q8_0 dot products in batches and exponentials 8 rows at a time.

## Results

Saluki 27B at 150K on the RX 9070 desktop, 2420 MiB decode pool on the GPU, no drafting:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/figures/split-dark.svg">
  <img src="../docs/figures/split-light.svg" alt="Saluki 27B at 150K: 8.9 tokens per second without the split, 11.3 with 30% of the streamed pages on the CPU, 11.7 with 40%; if the CPU part took no time, 12.6 at 30% and 16.3 at 50%">
</picture>

- **The gain:** 8.9 &rarr; 11.3 t/s at a share of 0.3 (+27%), and 11.7 at 0.4.
- **The ceiling:** a measurement mode that skips the CPU part (`LLAMA_KV_SPLIT_NOOP`, output wrong on purpose) reaches 12.6 t/s at 0.3 and 16.3 at 0.5. The real split is close to the ceiling at 0.3. Beyond that the CPU part is the critical path.
- **Memory bandwidth:** with the split, the PCIe stream and the CPU together read about 42 GB/s from DDR4 whose peak is about 51 GB/s. On that desktop there is little left to gain without faster memory.
- **At 250K:** Saluki writes 5.3 t/s with the split against 3.9 without.
- **No regression where nothing streams:** at 30K the whole cache fits on the GPU and auto never splits (33.8 t/s against 33.7 to 33.9 without).

### Where it does not pay: speculative decoding

With MTP drafting the model verifies 4 to 5 drafted tokens per step, so the CPU part has 5 times as many query vectors per KV head. It becomes bound by arithmetic rather than memory. Fixed shares lose speed (Qwen3.8 at 125K: 23.1 t/s at 0.3 against 32.6 without), and auto stays at no split (33.6 t/s against 32.6 to 34.0 without). The ceiling measurement shows roughly 1.3 to 1.4x would be available per verify pass with a CPU part 2 to 3x faster than today's.

### On an NVIDIA laptop GPU

On an NVIDIA laptop (GTX 1650 Max-Q, i7-9750H, DDR4-2667, PCIe 3.0) with Qwen3.5 4B, the split gives +19% at 125K over a short answer and +25% once auto has settled at 0.3. At 64K little streams and auto stays off. Every layer's output was checked against exact attention there: as close with the split as without. [Details](../second-machine/README.md).

## Related work

- HGCA (arXiv 2507.03153): the GPU attends densely over recent KV and the CPU sparsely over the rest, merged by log-sum-exp. Sparse, so approximate; no code found.
- JazzyJJ0601/attention-offload: an exact CPU/GPU split in PyTorch, without a streaming tier.
- Samsung's CXL near-memory demonstration: hot pages on the GPU, attention results computed by the memory device.

Upstream llama.cpp has nothing like this. As far as we found, an exact split inside ggml combined with a streaming KV tier, on a consumer AMD card, is new here.

## Limits

- HIP (RDNA 4) only in this fork. Elsewhere the split switches itself off with a warning. The CUDA results come from six patches to RaymondHuang's fork, in `kvstream/second-machine/patches/`.
- No gain with speculative decoding (above).
- The gain is bounded by host memory bandwidth, which the stream and the CPU share.

## Use it

```bash
LLAMA_KV_SPLIT=auto MODEL=/path/to/model.gguf kvstream/scripts/serve-long.sh 163840 8090
LLAMA_KV_SPLIT=0.3 LLAMA_KV_SPLIT_THREADS=12 MODEL=... kvstream/scripts/serve-long.sh 163840 8090
```

The work is also on the branch `split-attention`, one commit per step, with the tags `split-attention-v1` and `split-attention-v2`. The scripts behind the tables are `kvstream/bench/run-contention.sh`, `run-split.sh` and `run-split-sweep.sh`, and the logs are in `kvstream/results/rx9070-ryzen5900x/`.
