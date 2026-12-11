# kvstream: measurements, scripts and how to run

Everything this repository adds outside the C++ and GPU code lives in this folder. The code changes themselves are ordinary commits in the tree; the root [README](../README.md) lists them.

| folder | contents |
| --- | --- |
| `scripts/` | `build-rocm.sh` (HIP build for gfx1201), `serve-long.sh` (long-context server), `make-figures.py` |
| `bench/` | the long-context probe (`longctx.py`), the save/restore test, and the run script behind every table below |
| `results/` | the raw logs of those runs, one folder per tested system |
| `design/` | [split attention](design/split-attention.md) and [the copy stall](design/copy-stall.md) |
| `second-machine/` | [the NVIDIA laptop example](second-machine/README.md): patches for the CUDA fork and its results |
| `docs/figures/` | the figures and `data.json`, which names the log behind each number |

## Tested systems

The numbers come from these systems. They are examples of where the stream has been measured, not requirements.

| | AMD desktop | NVIDIA laptop |
| --- | --- | --- |
| GPU | Radeon RX 9070 (non-XT): 56 CUs, 16 GB, gfx1201 | GeForce GTX 1650 Max-Q: 4 GB, sm_75, 35 W |
| CPU | Ryzen 9 5900X, 12 cores | Core i7-9750H, 6 cores |
| Memory | 60 GB dual-channel DDR4-3200 | 32 GB dual-channel DDR4-2667 |
| Bus | PCIe 4.0 x16 | PCIe 3.0 x16 |
| Software | Ubuntu, this fork; tested with ROCm 7.1, 7.2 and 10.2 (the logged runs: ROCm 7.1, Ubuntu packages) | Ubuntu, CUDA 12.4, RaymondHuang's CUDA fork with [six patches](second-machine/patches/) |
| Logs | `results/rx9070-ryzen5900x/` | `results/gtx1650-i7-9750h/` |

The upstream fork's own numbers (see [README-kvstream-fork.md](../README-kvstream-fork.md)) come from an RX 9070 XT with IQ4_XS weights, recommend PCIe 5.0 and DDR5, and are not directly comparable: the XT has 64 compute units and a higher power limit.

## The probe

`bench/longctx.py <port> <tokens>` builds a prompt of the requested length from llama.cpp's own source files (public text, so anyone can rebuild it), hides one sentence with a code word at 10% depth, and at the end asks for the code word and a short summary of one of the files. A run passes when the code word comes back exactly and the summary is correct. The script prints reading (prefill) and writing (decode) speed as reported by the server.

## Results on the RX 9070 desktop

GPU power cap 198 W or 220 W, as noted per table.

### Qwen3.8 27B on a 16 GB card (198 W)

Qwen3.8 27B IQ3_S, MTP + n-gram drafting with ReplaySSM (the fork's defaults).

| config | context | prompt tokens | read t/s | write t/s | code word | VRAM | host RAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no streaming, q8 K / q8 V | 48K | 40,069 | 615 | 38.9 | found | 15.7 GB | 1.1 GB |
| streaming, q8 K / q4 V | 132K | 64,069 | 643 | 56.8 | found | 15.6 GB | 4.6 GB |
| streaming, q8 K / q4 V | 132K | 125,066 | 574 | 50.1 | found | 15.5 GB | 4.6 GB |
| streaming, q8 K / q4 V | 200K | 195,068 | 497 | 25.3 | found | 15.6 GB | 6.4 GB |

Without streaming the largest context that fits is about 48K. The 195K turn took 404 s, almost all of it reading; follow-up questions on the same text reuse the cache. The summaries were correct at every depth.

### An 8-bit V cache in the streaming kernel

The fork's paged decode kernel took a Q4_0 V cache only, and Q4_0 V made Qwen3.8 loop in coding tests. This repository adds a Q8_0 V variant; prompt reading routes Q8_0 V to the stock kernels. `test-backend-ops` passes all 4448 FLASH_ATTN_EXT cases against the CPU reference, including 178 paged and 44 contiguous Q8_0 V cases.

| depth | Q4_0 V read / write t/s (198 W) | Q8_0 V read / write t/s (220 W) | code word |
| --- | --- | --- | --- |
| 64K | 643 / 56.8 | 577 / 52.5 | found |
| 125K | 574 / 50.1 | 464 / 34.0 | found |
| 195K | 497 / 25.3 | 379 / 16.4 | found |

Q8_0 V moves about 30% more data per token over PCIe. The reading gap also comes from the stock prefill kernels: the fork's RDNA 4 prompt kernel takes Q4_0 V only.

With Q8_0 V, the Pi coding agent on Qwen3.8 at 96K context wrote at 57 to 64 t/s and read at 664 t/s, did not loop, and finished a C library task with its tests passing (22/22 on a hidden test harness, 0 valgrind errors). The Q4_0 V run of the same task looped.

### Read once, ask later (220 W, `bench/run-save-restore.sh`)

A 125,023-token document on the streaming server with `--slot-save-path`:

| step | time |
| --- | --- |
| read the document once | 212 s (590 t/s) |
| save the slot to disk | 25.5 s, 4.23 GB file (about 34 KB per token) |
| question 1, same server | 4.8 s total; only the 27 question tokens were read |
| cold restart of the server | 9 s |
| restore the slot from disk | 2.7 s |
| question 2 (the code word) | 1.9 s total: 34 tokens read in 0.85 s, answer at 57 t/s, code word correct |

A document read once can be questioned again within seconds instead of minutes. The restart bug reported upstream for hybrid models (restored state dropped on the first query after a restart) did not occur.

### Saluki 27B with vision, up to 250K (220 W, `bench/run-saluki.sh`)

Underdog Saluki 27B is a 2-bit (IQ2 mix) Qwen3.8 with the same attention shape (16 attention layers of 64, 4 KV heads of 256, 6 query heads per KV head), so it streams with the same kernels and the same 34,816 bytes per token at q8 V. It has no MTP head (n-gram drafting only), and its weights plus vision projector take 8.5 GB instead of 12.1, which leaves room for a larger GPU pool. After the long prompt, one scanned journal page goes through the projector.

| decode pool (`--kv-resident-mib-decode`) | depth | read t/s | write t/s | code word | VRAM peak |
| --- | --- | --- | --- | --- | --- |
| 2420 MiB | 64K | 497 | 33.8 | found | 12.2 GB |
| 2420 MiB | 125K | 423 | 16.2 | found | 12.6 GB |
| 5400 MiB | 125K | 424 | 30.2 | found | 14.6 GB |
| 5400 MiB | 175K | 367 | 25.9 | found | 15.2 GB |
| 2420 MiB | 250K (256K window) | 311 | 3.9 | found | 12.7 GB |

With 5400 MiB the whole 125K cache stays on the card while writing (up to about 156K at q8 V), so writing nearly doubles. Reading is unchanged because it uses the separate 450 MiB prefill pool. The page image was read correctly in every run (table caption and all seven columns), also after the 175K and 250K prompts. Writing at 250K streams about 6 GB of cache per token from RAM, so a full window suits reading a large stack once and asking about it. With [split attention](design/split-attention.md) the 250K case writes 5.3 t/s.

Some deep reads in this series stopped on a copy stall. It is explained and fixed in [design/copy-stall.md](design/copy-stall.md).

### Against spilling the cache to RAM (`bench/run-nkvo.sh`, `bench/run-plain-vs-stream.sh`)

Is the stream more than letting the cache spill into RAM? The same build, model (Saluki), drafting and probe, with the cache in host RAM and attention on the CPU (`--no-kv-offload`) instead of `--kv-stream`:

| setup | 64K read / write t/s | 125K read / write t/s | VRAM |
| --- | --- | --- | --- |
| `--no-kv-offload` | 201 / 6.4 | 176 / 5.4 | 9.3 GB |
| `--kv-stream`, 2420 MiB pool | 497 / 33.8 | 423 / 16.2 | 12.6 GB |
| `--kv-stream`, 5400 MiB pool | | 424 / 30.2 | 14.6 GB |

The code word was found everywhere. At 125K the stream reads 2.4x faster (5 instead of 12 minutes) and writes 3 to 5.6x faster. The `--no-kv-offload` run's 5.4 t/s at 125K was helped by n-gram drafting (41 of 44 drafts accepted). The comparison with plain llama.cpp and with driver paging (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`) for Qwen3.8 is in the root [README](../README.md).

## About the logs

The logs are the servers' and scripts' own output, with three kinds of edits: local paths are shortened (`<repo>`, `models/`, `slots/`), status lines of the test system's own service control are removed, and the probe's code-word sentence is shown in its current wording ("the code word for the long-context test"), which differs by one word from the wording used in the runs. Token counts in new runs can therefore differ from the logged ones by a token or two.

## Build

`scripts/build-rocm.sh` builds `llama-server` and `llama-bench` into `build-hip/` with HIP through `/usr/lib/llvm-21/bin/clang` (Ubuntu's ROCm 7.1 packages) and the fork's own cmake options. Two changes to the fork's build, both in the server's web-UI step and none in the GPU code:

- `-DLLAMA_USE_PREBUILT_UI=OFF`: the fork's build number has no prebuilt UI on Hugging Face, so the download fails.
- `-DLLAMA_UI_GZIP=OFF`: gzipping the UI files fails across a symlinked source path.

With the prebuilt UI off, set `UI_DIST` to the `tools/ui/dist` folder of any built llama.cpp; the script copies it. For the tests, configure with `-DLLAMA_BUILD_TESTS=ON` and build `test-backend-ops` and `test-fa-lse`.

## Run

`MODEL=model.gguf scripts/serve-long.sh [ctx] [port]` (defaults 204800 and 8090).

- `--kv-stream` takes `-ctk q8_0` with `-ctv q8_0` (the script's default, for coding) or `-ctv q4_0` (`CTV=q4_0`, faster).
- Only models with head size 256 and 6 query heads per KV head stream (the paged kernels' shape). Qwen3.8 27B and models built on it qualify; gpt-oss (head 64), Qwen2.5-Coder (head 128) and Mistral Small 3.x (head 128, 4 query heads per KV head) do not yet.
- One model on a 16 GB card at a time.
- Optional environment variables: `MMPROJ` (vision projector), `TEMPLATE` (chat template file), `SPEC` (drafting arguments), `POOL_MIB` (decode pool), `BUDGET` (thinking budget), and `LLAMA_KV_SPLIT` for [split attention](design/split-attention.md).

The bench scripts start their own server on port 8099 and refuse to start if more than 4 GB of GPU memory is in use. `GPU_FREE_CMD` and `GPU_RESTORE_CMD` can hold commands that stop and restart other GPU users around a run; `DRM_CARD` names the card in `/sys/class/drm` (default `card1`).

## Open

- Split attention with speculative decoding: the CPU part is bound by arithmetic there and would need to be 2 to 3x faster.
- A larger prefill pool (`--kv-resident-mib`, now 450) for models with small weights: reading is the slow part at depth.
- Port the RDNA 4 prompt kernel to Q8_0 V.
- Kernel variants for other attention shapes (head 128 with 4 query heads per KV head; head 256 with 8 to 16).
- Rebase onto current upstream llama.cpp.
