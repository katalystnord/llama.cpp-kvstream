# A larger GPU pool for models with small weights

The GPU pool that holds cache pages while the model writes has a fixed size (2420 MiB by default). A model with smaller weights leaves GPU memory unused. Giving that memory to the pool keeps more of the cache, or all of it, on the card, so less streams over PCIe for every token.

## How it works

- `--kv-resident-mib-decode` (`POOL_MIB` in `serve-long.sh`) sets the pool used while writing. The prompt-reading pool (`--kv-resident-mib`, 450 MiB) is separate.
- The cache per token is fixed by the model's attention shape: 34,816 bytes per token at q8_0 K and V for Qwen3.8 and models built on it. A 5400 MiB pool holds about 156K tokens.
- While the whole cache fits in the pool, nothing streams while writing.

## Results by system

| system | model | pool | writing at 125K | change |
| --- | --- | --- | --- | --- |
| RX 9070 desktop | Saluki 27B (2-bit, 7.9 GB), n-gram drafting | 2420 &rarr; 5400 MiB | 16.2 &rarr; 30.2 t/s | +86% |
| GTX 1650 laptop | | | not measured | |

### RX 9070 desktop

Underdog Saluki 27B is a 2-bit Qwen3.8 with vision. Its weights plus vision projector take 8.5 GB instead of 12.1 for Qwen3.8 IQ3_S. After the long prompt, one scanned journal page goes through the projector.

| pool | depth | read t/s | write t/s | code word | VRAM peak |
| --- | --- | --- | --- | --- | --- |
| 2420 MiB | 64K | 497 | 33.8 | found | 12.2 GB |
| 2420 MiB | 125K | 423 | 16.2 | found | 12.6 GB |
| 5400 MiB | 125K | 424 | 30.2 | found | 14.6 GB |
| 5400 MiB | 175K | 367 | 25.9 | found | 15.2 GB |
| 2420 MiB | 250K (256K window) | 311 | 3.9 | found | 12.7 GB |

- **Writing** nearly doubles at 125K, because the whole cache stays on the card.
- **Reading** is unchanged, because it uses the separate prompt pool.
- **Vision** still works at depth: the page image was read correctly in every run (table caption and all seven columns), also after the 175K and 250K prompts.
- **At 250K** writing streams about 6 GB of cache per token, so a full window suits reading a large stack once and asking about it ([read once, ask later](read-once.md)).

### GTX 1650 laptop

Not measured. The CUDA fork sizes its GPU arena with `--shared-device-memory-mib` (896 MiB in the runs).

## Limits

- The pool can only use what the weights leave free; with Qwen3.8 IQ3_S on 16 GB the default is close to the limit.
- A larger prompt pool, so that reading also gains, is open.

## Use it

```bash
POOL_MIB=5400 MODEL=/path/to/saluki.gguf MMPROJ=/path/to/mmproj.gguf \
  SPEC="--spec-type ngram-mod --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 32 --spec-ngram-mod-n-match 24" \
  kvstream/scripts/serve-long.sh 180224 8090
```

Script: `bench/run-saluki.sh`.
