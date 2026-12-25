# The measurements of 2026-12-25 on r630

kv-stream against kv-window on one card. Results: [`kvstream-vs-window-r630-2026-12-25.jsonl`](../../results/rx9070-ryzen5900x/kvstream-vs-window-r630-2026-12-25.jsonl), one line per depth.

- kv-window and no streaming: stew675's release r630 (`v20-9c6a37dab-r630`), unchanged. kv-stream: tag `v2-2026-12-25` of [llama.cpp-kvstream-amd](https://github.com/katalystnord/llama.cpp-kvstream-amd); the `cmp`, `cdraft`, `ddraft` and `h256` rows were measured shortly before its last code change, the wait for freed card memory.
- Server: `-np 1 -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 512`, `--kv-resident-mib 450` for kv-stream while reading (250 in the `rddraft` rows and the `d256` kv-stream row), `GGML_CUDA_MMB_CACHE=0 GGML_CUDA_FA_STAGE_MAX_MB=1` to save card memory (the `stock` rows leave these two out: same speed).
- Drafting, where on: `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 32 --spec-ngram-mod-n-match 24`.
- `speed.py` reads one text to growing depths and writes 200 tokens at each, greedy, without the chat template. `facts.py` hides six facts in the text and asks for them. `compare-text.txt` is source code of llama.cpp.

Row names: `cmp-s1200-2` is kv-stream (`s`) with 1200 MiB while writing, second round; `r` is kv-stream with the small ring (`LLAMA_KV_STREAM_WAVE=24,4`); `w16384` is kv-window with 16,384 cells; `none` is no streaming. `h256` and `d256` have a 256K window, without and with drafting. `c36` is Qwen3.6 35B-A3B, `c4` is Qwen4 35B-A3B. `server_mib_*` is the card memory in use minus what was in use before the server started.

Rows that end early, or are missing (kv-window 8,192 in the 256K window with drafting): a run was stopped when less than 1 GiB of card memory was free, because the desktop runs on the same card. In `fwdraft-s700-2` the memory is too low by about 0.4 GiB, a browser was closed during the run. In some rows before the last code change kv-stream shows a peak 0.3 to 0.6 GiB above its normal level, for some 20 ms: the driver hands freed memory back late. `freetime.cpp`, `freepeak.cpp` and `peaks.py` show it; the change waits for it.
