# Tested systems

The systems the ideas have been measured on. They are examples, not requirements. Each idea's page has a results table with one row per system from this list.

## Hardware and software

| system | GPU | CPU | memory | bus | software | logs |
| --- | --- | --- | --- | --- | --- | --- |
| RX 9070 desktop | AMD Radeon RX 9070 (non-XT): 56 CUs, 16 GB, gfx1201; power cap 198 or 220 W as noted | AMD Ryzen 9 5900X, 12 cores | 60 GB dual-channel DDR4-3200 | PCIe 4.0 x16 | Ubuntu; this fork (HIP); tested with ROCm 7.1, 7.2 and 10.2, logged runs on ROCm 7.1 (Ubuntu packages) | [`results/rx9070-ryzen5900x/`](results/rx9070-ryzen5900x/) |
| GTX 1650 laptop | NVIDIA GeForce GTX 1650 Max-Q: 4 GB, Turing (sm_75), 35 W | Intel Core i7-9750H, 6 cores | 32 GB dual-channel DDR4-2667 | PCIe 3.0 x16 | Ubuntu; CUDA 12.4, driver 595; RaymondHuang's CUDA fork at `bcf1a81d6` with [six patches](cuda/patches/) | [`results/gtx1650-i7-9750h/`](results/gtx1650-i7-9750h/) |

## Models

| system | model | why | cache | drafting |
| --- | --- | --- | --- | --- |
| RX 9070 desktop | [Qwen3.8 27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) IQ3_S (12.0 GB, with the MTP head) | the target: a 27B model on a 16 GB card | q8_0 K; q4_0 or q8_0 V as noted | MTP + n-gram with ReplaySSM |
| RX 9070 desktop | [Underdog Saluki 27B](https://huggingface.co/ConwayResearch/Underdog-Saluki-27B-1.0) IQ2 mix (7.9 GB) with its vision projector | smaller weights leave room for more cache on the GPU | q8_0 K and V | n-gram only (no MTP head), or none as noted |
| GTX 1650 laptop | Qwen3.5 4B Q4_K_M | a 27B model does not fit in 4 GB | q8_0 K and V | none (no MTP head) |

All three have the attention shape the paged kernels take: head size 256 and 6 query heads per KV head. On the laptop GPU the display runs on the integrated GPU, so all 4 GB are free for the model.

## Comparing systems

The ideas are the same on every system, but the numbers are not comparable across rows: the models, the cache types, the drafting and the power limits differ. Compare within a row: the idea switched off against switched on, on the same system with the same model.

The upstream fork's own numbers (see [README-kvstream-fork.md](https://github.com/katalystnord/llama.cpp-kvstream-amd/blob/v1-2026-12-11/README-kvstream-fork.md)) come from an RX 9070 XT with IQ4_XS weights, a 4-bit V cache, PCIe 5.0 and DDR5. The XT has 64 compute units and a higher power limit.

## Adding a system

Run the probe and the scripts in [run.md](run.md), put the logs in `results/<gpu>-<cpu>/`, add a row to the tables above, and add a row to the results table of each idea that was measured.
