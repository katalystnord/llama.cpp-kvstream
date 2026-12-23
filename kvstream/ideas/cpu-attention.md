# A CPU attention kernel for split attention

[Split attention](split-attention.md) gives the CPU part of every token's attention. ggml's CPU flash attention was written for correctness tests, not for that hot path: on its own it processed about 14 GB/s of cache and was bound by arithmetic, using about a tenth of what the cores can do. This repository adds a decode path that is 2 to 2.3x faster, and a log-sum-exp output so the CPU's part can be merged exactly with the GPU's.

## How it works

- **Log-sum-exp output:** all three CPU flash-attention paths can write the per-row log-sum-exp, the value the merge needs. `tests/test-fa-lse` checks that a CPU part merged with a GPU part equals attention over everything.
- **Grouped-query path:** one work item serves all query heads that share a KV head (6 for Qwen3.8), so each K/V row is read and converted once instead of six times.
- **Whole rows:** the host copy of the cache interleaves the KV heads in each row, so a work item reads whole rows rather than a quarter of each.
- **Blocks:** scores for 16 cells at a time, then one softmax step; q8_0 dot products in batches and exponentials 8 rows at a time.

## Results by system

| system | CPU | CPU alone, 1 query token | split attention with it |
| --- | --- | --- | --- |
| RX 9070 desktop | Ryzen 9 5900X | 2 to 2.3x faster: 27 to 36 GB/s of cache | Saluki 27B at 150K: 8.1 &rarr; 11.3 t/s at share 0.3, 16 threads |
| GTX 1650 laptop | Core i7-9750H | not measured on its own | part of the [split attention](split-attention.md) result (+19% at 125K) |

### RX 9070 desktop

Ryzen 9 5900X, one 256K-cell layer pass, q8_0 K and V, Qwen3.8 attention shape. "1 / 5 query tokens" is plain decoding against decoding that verifies drafted tokens.

| step | CPU alone, 1 / 5 query tokens | split attention, Saluki 150K, no drafting | split attention, Qwen3.8 125K, MTP drafting |
| --- | --- | --- | --- |
| first split (grouped-query path) | 15 / 4.5 GB/s | 10.1 t/s (share 0.2) | |
| whole rows per work item | 19.6 / 4.5 GB/s | 11.4 t/s (0.3) | 15.9 t/s at 0.2 (33.8 without) |
| blocks of 16 rows | 25 / 7.3 GB/s | 11.5 t/s (0.3) | 31.7 t/s at 0.1 |
| batched q8_0 scores, vector exp | 27 to 36 / 8.3 to 9.9 GB/s | 11.3 t/s (0.3), 11.7 (0.4) | 23.1 t/s at 0.3 (32.6 without) |

For reference, the stock kernel processed 14.2 to 14.4 GB/s at 64K and 256K cells in `test-backend-ops perf` (a different benchmark from the table above).

### GTX 1650 laptop

The log-sum-exp output and the grouped-query path are ported to the CUDA fork ([patch 2](../cuda/patches/)). The kernel was not benchmarked on its own there.

## Limits

- With 5 query tokens per step (speculative decoding) the kernel is still bound by arithmetic, which is why split attention does not pay with drafting yet.

## Use it

The kernel is used automatically by split attention. Benchmark: `bench/build-fa-cpu-layout.sh` and `bench/fa-cpu-layout.cpp`; `test-backend-ops perf -b CPU -o FLASH_ATTN_EXT` for the stock perf cases.
