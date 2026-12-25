# How to run

## On ROCm

Tag `v2-2026-12-25` of [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd), measured with ROCm 10.2 on an RDNA 4 GPU (gfx1201). Build it with the cache types you use compiled in:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGGML_HIP_NO_VMM=OFF -DCMAKE_PREFIX_PATH=/opt/rocm \
  "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16"
cmake --build build --target llama-server
```

```bash
build/bin/llama-server -m model.gguf -c 98304 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 512 \
  --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1600
```

- `--kv-resident-mib-decode` is the card memory for the cache while writing: more is faster. On a 16 GB card with a desktop on it, 1200 to 1600 fits Qwen3.8 27B (3-bit) with a 98K window.
- For a 256K window add `LLAMA_KV_STREAM_WAVE=24,4` in front (one small ring instead of buffers that grow with the context) and take 1200, or 900 with drafting on and `--kv-resident-mib 250`.
- Drafting with the model's MTP head: `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4`.

How it was measured: [`bench/r630/`](bench/r630/README.md).

## On ROCm, the version of 2026-12-11

Run these in [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd) at tag `v1-2026-12-11`, which has the code and the same scripts.

Linux, ROCm and an RDNA 4 GPU (gfx1201). Tested with ROCm 7.1, 7.2 and 10.2.

### Build

```bash
UI_DIST=/path/to/llama.cpp/build/tools/ui/dist kvstream/scripts/build-rocm.sh
```

`scripts/build-rocm.sh` builds `llama-server` and `llama-bench` into `build-hip/` with HIP through `/usr/lib/llvm-21/bin/clang` (as with Ubuntu's ROCm packages) and the fork's own cmake options. Two changes to the fork's build, both in the server's web-UI step and none in the GPU code:

- `-DLLAMA_USE_PREBUILT_UI=OFF`: the fork's build number has no prebuilt UI on Hugging Face, so the download fails.
- `-DLLAMA_UI_GZIP=OFF`: gzipping the UI files fails across a symlinked source path.

With the prebuilt UI off, `UI_DIST` points at the `tools/ui/dist` folder of any built llama.cpp, and the script copies it. For the tests, configure with `-DLLAMA_BUILD_TESTS=ON` and build `test-backend-ops` and `test-fa-lse`.

### Run

```bash
MODEL=/path/to/model.gguf kvstream/scripts/serve-long.sh 204800 8090
LLAMA_KV_SPLIT=auto MODEL=/path/to/model.gguf kvstream/scripts/serve-long.sh 163840 8090
```

`serve-long.sh [ctx] [port]` (defaults 204800 and 8090):

- `--kv-stream` takes `-ctk q8_0` with `-ctv q8_0` (the default, for coding) or `-ctv q4_0` (`CTV=q4_0`, faster). See [the 8-bit V cache](ideas/q8-v-cache.md).
- Only models with head size 256 and 6 query heads per KV head stream (the paged kernels' shape). Qwen3.8 27B and models built on it qualify; gpt-oss (head 64), Qwen2.5-Coder (head 128) and Mistral Small 3.x (head 128, 4 query heads per KV head) do not yet.
- One model on a 16 GB card at a time.
- Optional environment variables: `MMPROJ` (vision projector), `TEMPLATE` (chat template file), `SPEC` (drafting arguments), `POOL_MIB` (decode pool, see [a larger GPU pool](ideas/gpu-pool.md)), `BUDGET` (thinking budget, default 2000), `LLAMA_KV_SPLIT` and `LLAMA_KV_SPLIT_THREADS` (see [split attention](ideas/split-attention.md)).

## On CUDA (RaymondHuang's fork with patches)

This fork's GPU code targets HIP. On NVIDIA, the ideas run in [RaymondHuang210129's adaptive KV streaming fork](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) at `bcf1a81d6` with the six patches in [`cuda/patches/`](cuda/patches/):

1. a build option that leaves out the head-512 kernels, which need more than 24 GB of RAM each to compile;
2. CPU flash attention with log-sum-exp output and the grouped-query decode path ([CPU attention kernel](ideas/cpu-attention.md));
3. a cached host copy of the KV cache when the split is on;
4. split attention (`LLAMA_KV_SPLIT`, `LLAMA_KV_SPLIT_VERIFY`);
5. `LLAMA_KV_SPLIT=auto`, and the ceiling measurement mode (`LLAMA_KV_SPLIT_NOOP`);
6. the log-sum-exp test and the measurement scripts (`scripts/kv-stream-split/`).

```bash
git clone https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming
cd llama.cpp-adaptive-kv-streaming
git checkout bcf1a81d6
git am /path/to/llama.cpp-kvstream/kvstream/cuda/patches/*.patch
cmake -B build-sm75 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_CUDA_KV_STREAM_D512=OFF \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q4_0-q4_0;q8_0-q4_0;q8_0-q8_0;q5_1-q5_1"
cmake --build build-sm75 --target llama-server test-fa-lse --parallel 3
```

Set `CMAKE_CUDA_ARCHITECTURES` for your card. The streaming server as measured on the GTX 1650 laptop (131K window, 896 MiB GPU arena):

```bash
build-sm75/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf --ctx-size 131072 --parallel 1 --n-gpu-layers 999 \
  --flash-attn on --fit off --cache-type-k q8_0 --cache-type-v q8_0 --no-mmproj --spec-type none \
  -b 256 -ub 256 --shared-device-memory-mib 896
```

Add `LLAMA_KV_SPLIT=auto LLAMA_KV_SPLIT_THREADS=6` to the environment for split attention.

## The long-context probe

`bench/longctx.py <port> <tokens>` builds a prompt of the requested length from llama.cpp's own source files (public text, so anyone can rebuild it), hides one sentence with a code word at 10% depth, and at the end asks for the code word and a short summary of one of the files. A run passes when the code word comes back exactly and the summary is correct. It prints reading (prefill) and writing (decode) speed as reported by the server.

## The bench scripts

Each table on the idea pages names the script behind it, in `bench/`. The scripts start their own server on port 8099 and refuse to start if more than 4 GB of GPU memory is in use.

- `GPU_FREE_CMD` and `GPU_RESTORE_CMD` can hold commands that stop and restart other GPU users around a run.
- `DRM_CARD` names the card in `/sys/class/drm` (default `card1`).
- `SALUKI_DIR`, `MODEL` and similar variables point at the models; each script says which it needs.

## About the logs

The logs in `results/` are the servers' and scripts' own output, with three kinds of edits: local paths are shortened (`<repo>`, `models/`, `slots/`), status lines of the test system's own service control are removed, and the probe's code-word sentence is shown in its current wording ("the code word for the long-context test"), which differs by one word from the wording used in the runs. Token counts in new runs can therefore differ from the logged ones by a token or two.
