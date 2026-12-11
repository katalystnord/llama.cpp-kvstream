# Example: an NVIDIA laptop GPU

The same measurements on very different hardware from the RX 9070 desktop: a small NVIDIA laptop GPU on an older bus. Streaming the KV cache still extends the context well past what fits, and still beats both ways of spilling the cache to RAM.

## Hardware

| | |
| --- | --- |
| GPU | NVIDIA GeForce GTX 1650 Max-Q: 4 GB, Turing (sm_75), 35 W |
| GPU link | PCIe 3.0 x16 |
| CPU | Intel Core i7-9750H: 6 cores, 12 threads, AVX2 and FMA |
| RAM | 32 GB DDR4-2667, dual channel (42.7 GB/s theoretical) |
| Software | Ubuntu, NVIDIA driver 595, CUDA 12.4 |

The display runs on the integrated GPU, so all 4 GB of the NVIDIA card are free for the model.

## Code and model

This fork targets ROCm and RDNA 4. On CUDA the base is [RaymondHuang210129's adaptive KV streaming fork](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) at `bcf1a81d6`, with six patches from this work:

1. a build option that leaves out the head-512 kernels, which need more than 24 GB of RAM each to compile;
2. CPU flash attention with log-sum-exp output and the grouped-query decode path;
3. a cached host copy of the KV cache when the split is on;
4. split attention (`LLAMA_KV_SPLIT`);
5. `LLAMA_KV_SPLIT=auto`, and the ceiling measurement mode;
6. the log-sum-exp test and the measurement scripts.

The model is Qwen3.5 4B (Q4_K_M), since a 27B model does not fit in 4 GB. It has 8 full-attention layers with 4 KV heads of 256 and no MTP head, so there is no drafting. KV cache q8_0 K and V, greedy sampling, batch and ubatch 256, one slot.

## Results

Writing speed in tokens per second:

| | 8K | 32K | 42K | 64K | 125K |
| --- | --- | --- | --- | --- | --- |
| plain llama.cpp (the most that fits: 43K) | 25.7 | 19.2 | 17.4 | does not fit | does not fit |
| spill: cache in RAM, CPU attention | | 8.5 | | 5.4 | |
| spill: driver pages to RAM | | | | 3.1 | |
| KV stream | 25.5 | 19.0 | | 13.9 | 7.0 |
| KV stream with split attention (auto) | | | | 13.8 (stays off) | 8.3 |

- **Context:** the stream reaches 2.9 times plain's largest context. Where both run, it costs at most 1.2%.
- **Against spilling:** at 64K the stream writes 2.6 times faster than CPU attention and 4.5 times faster than driver paging. On the RX 9070 desktop the gap is about 10 times.
- **Reading speed** is level with spilling at these depths. On this GPU reading is bound by arithmetic, not by where the cache lives.
- **Not measured:** spilling at 125K. Each request would take more than 30 minutes.
- **Split attention:** +19% at 125K over a short answer, +25% once auto has settled at 0.3. At 64K little streams and auto stays off, as it should.
- **Exactness:** every layer's output was checked against exact attention. It is as close with the split as without.

## Reproduce

```bash
git clone https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming
cd llama.cpp-adaptive-kv-streaming
git checkout bcf1a81d6
git am /path/to/llama.cpp-kvstream/kvstream/second-machine/patches/*.patch
cmake -B build-sm75 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_CUDA_KV_STREAM_D512=OFF \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q4_0-q4_0;q8_0-q4_0;q8_0-q8_0;q5_1-q5_1"
cmake --build build-sm75 --target llama-server test-fa-lse --parallel 3
```

The streaming server as measured (131K window, 896 MiB GPU arena):

```bash
build-sm75/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf --ctx-size 131072 --parallel 1 --n-gpu-layers 999 \
  --flash-attn on --fit off --cache-type-k q8_0 --cache-type-v q8_0 --no-mmproj --spec-type none \
  -b 256 -ub 256 --shared-device-memory-mib 896
```

Add `LLAMA_KV_SPLIT=auto LLAMA_KV_SPLIT_THREADS=6` to the environment for split attention. Set the CUDA architecture for your card. The patches are in [`patches/`](patches/), the measurement scripts come with patch 6 (`scripts/kv-stream-split/`), and the logs are in [`kvstream/results/gtx1650-i7-9750h/`](../results/gtx1650-i7-9750h/).
