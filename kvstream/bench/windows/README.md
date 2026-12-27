# Writing speed against context window size, 2026-12-27

Every window is filled to 1,024 tokens below its size with one text (`../r630/compare-text.txt`, source code of llama.cpp),
then 200 tokens are written, greedy, without drafting. One run per point, on a quiet computer. The graphs:
`kvstream/scripts/make-window-graphs.py` from `kvstream/docs/figures/windows.json`.

## AMD Radeon RX 9070 16 GB, Ryzen 9 5900X, 64 GB DDR4, PCIe 4.0 x16

Results: [`windows-2026-12-27.jsonl`](../../results/rx9070-ryzen5900x/windows-2026-12-27.jsonl), measured with [`speed.py`](../r630/speed.py).
Model: Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf. All: `-np 1 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 512`.

| rows | build | setting |
|---|---|---|
| `win-r1200` | kv-stream, llama.cpp-kvstream-amd at tag `v2-2026-12-25`, ROCm 10.2 | `--kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1200`, `LLAMA_KV_STREAM_WAVE=24,4` |
| `win-w12288` | stew675 r630 unchanged, ROCm 10.2 | `--kv-window 12288` |
| `std` | official llama.cpp b13713, Vulkan | `-card`: `-ngl 999 --fit off`; `-fitN`: automatic placement with `-fitt N` |

- The desktop runs on the same card, so a run is stopped when less than 1 GiB of card memory is free. Standard llama.cpp uses
  more memory while reading than it plans for, so the margin had to grow: the rows show the smallest of the margins tried (1230,
  1500, 1900, then 2200, 2600 and 3000 MiB) that finished. At 96K everything on the card did not finish.
- `win-r1200-256K` ran beside a compile job; the graph uses its repeat, `win2-r1200-256K`. `std-72K` is not in the graph.

## GeForce GTX 1650 Max-Q 4 GB, Core i7-9750H, 32 GB

Results: [`windows-2026-12-27.jsonl`](../../results/gtx1650-i7-9750h/windows-2026-12-27.jsonl), measured with `speed-nvidia.py`.
Model: Qwen3.5-4B-Q4_K_M.gguf. All: `--parallel 1 -fa on -ctk q8_0 -ctv q8_0 --no-mmproj`.

| rows | build | setting |
|---|---|---|
| `stream-992ng` | kv-stream, llama.cpp-kvstream-nvidia (V3.3) | `-ngl 999 --fit off -b 256 -ub 128 --shared-device-memory-mib 992`, `GGML_CUDA_DISABLE_GRAPHS=1` |
| `standard` | official llama.cpp b13713, CUDA 12.8 | `-b 256 -ub 256`; `-ngl 999 --fit off` up to 40K, then `-fitt` 0 (48K), 64 (64K), 128 (96K), 256 (128K) |

- `GGML_CUDA_DISABLE_GRAPHS=1`: with this much memory given to streaming, CUDA's recorded graphs do not fit beside it from 64K on. Up to
  48K the speed is the same with and without (the `stream-16K`, `-32K` and `-48K` rows are with them).
- Standard at 16K, 32K and 40K, and the first two `stream` rows, are from 2026-12-25 with the same setup.
