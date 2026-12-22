# Read once, ask later: the read document saved with its cache

At depth, reading the prompt is the slow part: minutes for a large document. llama.cpp can save a slot's state, including its KV cache, to disk and restore it later. Measured here with the stream: a document read once (overnight, say) can be questioned again after a restart in seconds, because only the new question's tokens are read.

## How it works

- The server runs with `--slot-save-path`. After reading, the slot is saved to a file; later, on the same or a restarted server, it is restored and the next question reads only its own tokens.
- The file size follows the cache: about 34 KB per token for Qwen3.8 at q8_0 K / q4_0 V plus its recurrent state, 4.2 GB at 125K.
- The restart bug reported upstream for hybrid models (restored state dropped on the first query after a restart) did not occur in these runs.

## Results by system

| system | model | document | first read | after restore: question answered |
| --- | --- | --- | --- | --- |
| RX 9070 desktop | Qwen3.8 27B | 125K tokens | 212 s | 4.6 s (restore 2.7 s, then 1.9 s for the question) |
| GTX 1650 laptop | Qwen3.5 4B | 125K tokens | 36 min | 28 s, including the full answer |
| GTX 1650 laptop | Qwen3.5 4B | 64K tokens | 12 min | 12 s, including the full answer |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/figures/reask-dark.svg">
  <img alt="A 125K-token document on the RX 9070: 212 seconds to read it, 4.6 seconds to restore it from disk and answer, 4.8 seconds to answer while it is still loaded" src="../docs/figures/reask-light.svg">
</picture>

### RX 9070 desktop

A 125,023-token document on the streaming server (220 W):

| step | time |
| --- | --- |
| read the document once | 212 s (590 t/s) |
| save the slot to disk | 25.5 s, 4.23 GB file |
| question 1, same server | 4.8 s total; only the 27 question tokens were read |
| cold restart of the server | 9 s |
| restore the slot from disk | 2.7 s |
| question 2 (the code word) | 1.9 s total: 34 tokens read in 0.85 s, answer at 57 t/s, code word correct |

### GTX 1650 laptop

The probe's prompt read once with the stream, then restored from its slot file on a fresh server and asked again (times for the whole request, answer included):

| depth | first request | after restore | code word |
| --- | --- | --- | --- |
| 64K | 742 s (reading at 88 t/s) | 11.6 s | found |
| 125K | 2187 s (reading at 58 t/s) | 27.7 s | found |

## Limits

- Slot files are large (tens of KB per token) and tied to the model and cache types.

## Use it

```bash
MODEL=/path/to/model.gguf kvstream/scripts/serve-long.sh 204800 8090 --slot-save-path /path/to/slots
```

Then `POST /slots/0?action=save` with a filename after reading, and `POST /slots/0?action=restore` before asking. Script: `bench/run-save-restore.sh` (with `bench/save_restore.py`).
