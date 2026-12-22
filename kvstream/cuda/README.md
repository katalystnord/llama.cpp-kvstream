# Patches for RaymondHuang's CUDA streaming fork

Six patches that bring this repository's [CPU attention kernel](../ideas/cpu-attention.md) and [split attention](../ideas/split-attention.md) to [RaymondHuang210129's adaptive KV streaming fork](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) at `bcf1a81d6`. How to apply, build and run: [run.md](../run.md#on-cuda-raymondhuangs-fork-with-patches). Results on the GTX 1650 laptop are on each idea's page.

`data.json` holds the laptop's figure numbers, each with its log in `../results/gtx1650-i7-9750h/`; `make-data.py` rebuilds it.
