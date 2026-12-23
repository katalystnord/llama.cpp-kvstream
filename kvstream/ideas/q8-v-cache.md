# An 8-bit V cache in the streaming kernel

The streaming fork's paged decode kernel took a 4-bit (Q4_0) V cache only. A 4-bit V cache cuts the data that crosses PCIe by about a quarter (26,624 instead of 34,816 bytes per token), but in coding tests it made Qwen3.8 loop. This repository adds a Q8_0 V variant of the paged decode kernel, so long context can be used for coding.

## How it works

- **Decode:** the paged decode kernel gains a Q8_0 V template next to Q4_0. K stays Q8_0.
- **Prompt reading:** Q8_0 V is routed to the stock flash-attention kernels, because the fork's RDNA 4 prompt kernel takes Q4_0 V only.
- **Tests:** `test-backend-ops` passes all 4448 FLASH_ATTN_EXT cases against the CPU reference, including 178 paged and 44 contiguous Q8_0 V cases.
- **Cost:** Q8_0 V moves about 30% more data per token over PCIe.

## Results by system

| system | model | Q4_0 V: read / write t/s at 125K | Q8_0 V: read / write t/s at 125K | coding test |
| --- | --- | --- | --- | --- |
| RX 9070 desktop | Qwen3.8 27B, MTP drafting | 574 / 50.1 (198 W) | 464 / 34.0 (220 W) | Q4_0 V loops; Q8_0 V passes 22/22 |
| GTX 1650 laptop | | not measured | not measured | not measured |

### RX 9070 desktop

Qwen3.8 27B IQ3_S, q8_0 K, the long-context probe:

| depth | Q4_0 V read / write t/s (198 W) | Q8_0 V read / write t/s (220 W) | code word |
| --- | --- | --- | --- |
| 64K | 643 / 56.8 | 577 / 52.5 | found |
| 125K | 574 / 50.1 | 464 / 34.0 | found |
| 195K | 497 / 25.3 | 379 / 16.4 | found |

The two runs used different GPU power caps, so the gap (8 to 35%) is an upper bound on the cost of the larger cache. Part of the reading gap comes from the stock prompt kernels, not from the data size.

With Q8_0 V, the Pi coding agent on Qwen3.8 at 96K context wrote at 57 to 64 t/s and read at 664 t/s, did not loop, and finished a C library task with its tests passing (22/22 on a hidden test harness, 0 valgrind errors). The Q4_0 V run of the same task looped.

### GTX 1650 laptop

Not measured: the laptop runs RaymondHuang's CUDA fork, which has its own kernels. Its runs used a Q8_0 K and V cache throughout.

## Limits

- Prompt reading with Q8_0 V uses the stock kernels until the RDNA 4 prompt kernel is ported.
- Q4_0 V stays available (`CTV=q4_0`) where speed matters more than coding quality.

## Use it

`kvstream/scripts/serve-long.sh` uses Q8_0 V by default; `CTV=q4_0` selects the 4-bit cache. Script: `bench/run-gpu-test.sh`.
