# The copy stall: a deadlock between the stream's copies and HIP's write-backs

**Status: fixed.** Pages evicted from the GPU pool are now written back to host memory by a copy kernel on the compute stream instead of an SDMA copy.

While reading a very long prompt with `--kv-stream`, the server could stop: one layer's page copy never completed, and the stream's 30-second watchdog aborted the request. It happened only in deep runs and not every time, so it looked like a random hardware or size problem. It was neither. It was a deadlock between two users of the same ROCm SDMA queue.

## Symptoms

- **Where:** Saluki 27B (2-bit), q8_0 K and V cache, a 256K window, reading a 250K-token prompt on an RX 9070 with ROCm 7.1. 7 of 11 such reads stalled, most of them near 166K tokens. Qwen3.8 27B passed its three runs at 250K, but the mechanism is the same for any model.
- **The stream's state at every stall:** one layer copy submitted and never completed, and the next one queued behind it.

      E wait_for: stalled for 30.0 s waiting for copies to land (layer 9, tag 298)
      E log_state: tag 299, jobs 299 queued / 297 done, layer copies 4763 queued / 4761 published

- **Lost, not slow:** with a much longer watchdog, the attention kernel's own 60-second trap fired first. A copy that normally takes about 15 ms never arrived.
- **No hardware fault:** the kernel log shows no amdgpu faults, SDMA timeouts or GPU resets.

## The cause

1. The stream's copy engine submits its host-to-device page copies with `hsa_amd_memory_async_copy_on_engine` on engine id `0x2`. ROCr turns the engine id into a queue index with `ffs()`, so `0x2` selects index 2, `BlitDevToHost`. That is ROCr's shared device-to-host queue, not a private queue on a spare engine.
2. HIP writes evicted pool pages back to host memory with `ggml_backend_tensor_get_async` on the compute stream. It picks a free SDMA engine per copy. When none is free, it falls back to the plain `hsa_amd_memory_async_copy`, which chooses the queue by direction: device-to-host, the same `BlitDevToHost` queue.
3. The write-back depends on earlier work on the compute stream. ROCr implements that dependency as a `POLL_REGMEM` packet inside the SDMA queue, so the whole queue waits there until the dependency is met.
4. That earlier work includes the attention kernels of the batch in flight. They wait for page copies that the copy engine queues later, behind the poll. Nothing can move.

It depends on timing. The fallback happens only when both SDMA queues have pending work at the moment of a write-back, while the copy engine still has layers of the current batch to queue. Deeper prompts keep the stream's queue busier, which is why the stall appeared only in deep runs.

## Evidence

- **HIP's copy log** (`AMD_LOG_LEVEL=4`): over a whole run HIP chose engine `0x1` for all 11,241 of its engine-picked copies. The last three copies before the stall, all write-backs, found no engine free (status 1008, out of resources) and went through the plain API, each with a wait event.
- **A bpftrace of the submissions** (uprobes on the HSA copy calls, kprobes on the KFD eviction and restore paths): every copy call returned success, and the driver did not suspend any queue between model load and the abort. Write-back bursts just before a copy were routine (262 in the run), so the order alone was not the cause. The queue the write-back landed in was.
- **The source** (Ubuntu's ROCm 7.1 packages, rocr-runtime 7.1.0 and rocm-hipamd 7.1.0):
  - ROCr, `Runtime::CopyMemoryOnEngine`: `int engine_offset = ffs(engine_id);`
  - ROCr, `amd_gpu_agent.h`: `enum BlitEnum { BlitDevToDev, BlitHostToDev, BlitDevToHost, DefaultBlitCount };` so engine `0x1` is `BlitHostToDev` and `0x2` is `BlitDevToHost`.
  - ROCr, the plain copy's queue choice: device-to-host goes to `BlitDevToHost`.
  - ROCr, `amd_blit_sdma.cpp`, `SubmitLinearCopyCommand`: each dependency becomes `SDMA_PKT_POLL_REGMEM` packets ahead of the copy in the same queue.
  - HIP (clr), `DmaBlitManager::hsaCopy`: if no engine is free, `kUseRegularCopyApi = true` and the copy goes through `hsa_amd_memory_async_copy` with the stream's wait events.
  - On this card the blit queues are not pinned to engines (no xGMI SDMA engines), so engine ids name queues.

Moving the stream's copies to engine `0x1` would not help: HIP uses that queue for most of its own copies, with the same dependency polls.

## Options that were considered

1. **No HIP SDMA copies with dependencies while the stream copies:** write evicted pages back with a small copy kernel on the compute stream. Pinned host memory is visible to the device, so HIP issues no SDMA copy for them.
2. **A queue HIP cannot reach:** create the copy engine's own SDMA queue through libhsakmt and write its copy packets directly. Robust, but much more code.
3. **Ordering:** before any HIP copy that can depend on the batch in flight, wait until the copy engine has queued all of that batch's layers. Simple, but it must cover every HIP copy, and it costs overlap between host and GPU.

## The fix

Option 1, narrowed to what the logs show. `llama_kv_stream::evict()` writes pages back with a copy kernel on the compute stream (`copy_to_host` in the copy engine interface). It falls back to `ggml_backend_tensor_get_async` only when the host store is not pinned. Page loads (host to device) are unchanged: their fallback queue is `BlitHostToDev`, not the copy engine's.

**Verification** (`kvstream/bench/repro-stall.sh`, the same settings as the runs that stalled 7 of 11 times):

- 6 of 6 reads of the 250K probe clean: no stall messages, the code word found every time.
- Prompt reading 302 to 314 t/s, against 311 before the fix, so no cost.
- At the old failure rate, 6 clean reads in a row would happen by chance about 0.2% of the time.

**Not covered, and no stall seen from them:** the logits read-back at the end of a prompt and the MTP rows read every batch. These are also device-to-host copies with dependencies. More clean deep reads on more models would raise confidence further.

The copy engine itself comes from [achyudh's fork](https://github.com/achyudh/llama.cpp); the problem was reported there as a comment on [pull request 1](https://github.com/achyudh/llama.cpp/pull/1#issuecomment-6508771793). Split attention is not involved: the stalls happened with `LLAMA_KV_SPLIT` unset, and before split attention existed.

## Results by system

| system | model and setting | before the fix | after the fix |
| --- | --- | --- | --- |
| RX 9070 desktop | Saluki 27B, 256K window, 250K-token prompt, 2420 MiB pool | 7 of 11 deep reads stalled | 6 of 6 clean; prompt reading 302 to 314 t/s (311 before) |
| GTX 1650 laptop | | does not apply | does not apply |

On the laptop the deadlock cannot occur in this form: it comes from how ROCm's runtime maps copy engines to SDMA queues, and the laptop runs CUDA.

## Reproduce

```bash
SALUKI_DIR=/path/to/saluki ATTEMPTS=6 kvstream/bench/repro-stall.sh
```

Saluki 27B, a 256K window, a 2420 MiB pool and no drafting. It runs up to `ATTEMPTS` reads of the 250K probe (default 3) and stops at the first stall. The watchdog waits 900 s (`TIMEOUT` to change it), and the server logs at verbosity 4, so a stall shows whether the copy is slow or lost.
