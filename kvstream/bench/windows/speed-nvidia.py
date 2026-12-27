#!/usr/bin/env python3
"""One arm of the kv-stream / kv-window comparison (2026-12-23). The same text read to growing depths, 200 tokens written
at each, greedy, no drafting, so a writing step is one token. Card memory is sampled and split into reading and writing.
NVIDIA version of speed.py: card memory from nvidia-smi.
Usage: speed-nvidia.py PORT NAME BASELINE_MIB OUT.jsonl DEPTH..."""
import hashlib, json, os, subprocess, sys, threading, time, urllib.request
port, name, base, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
depths = [int(x) for x in sys.argv[5:]]
def smi(q): return int(subprocess.run(["nvidia-smi", f"--query-gpu=memory.{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)
used = lambda: smi("used")
total = smi("total")
samples, stop = [], threading.Event()
def sample():
    while not stop.is_set():
        samples.append((time.time(), used())); time.sleep(0.5)
def post(path, body, timeout=20000):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
threading.Thread(target=sample, daemon=True).start()
# llama.cpp's own sources, copied once so that every arm reads the same bytes
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare-text.txt")
text = open(src).read()
toks = post("/tokenize", {"content": text[:max(depths) * 6]})["tokens"]
if len(toks) < max(depths): sys.exit(f"{name}: source text has only {len(toks)} tokens")
for d in depths:
    t0 = time.time()
    r = post("/completion", {"prompt": toks[:d], "n_predict": 200, "temperature": 0, "ignore_eos": True, "cache_prompt": True})
    t1 = time.time(); x = r["timings"]; cut = t1 - x["predicted_ms"] / 1000
    rd = max((m for t, m in samples if t0 <= t < cut), default=0); wr = max((m for t, m in samples if cut <= t <= t1), default=0)
    row = {"arm": name, "load": float(open("/proc/loadavg").read().split()[0]), "depth": d, "read_n": x["prompt_n"], "read_tps": round(x["prompt_per_second"], 1),
           "write_n": x["predicted_n"], "write_tps": round(x["predicted_per_second"], 2), "ms_step": round(x["predicted_per_token_ms"], 1),
           "server_mib_read": rd - base, "server_mib_write": wr - base, "free_mib_low": total - max(rd, wr),
           "sha": hashlib.sha256(r["content"].encode()).hexdigest()[:12]}
    open(out, "a").write(json.dumps(row) + "\n"); print(json.dumps(row), flush=True)
stop.set()
