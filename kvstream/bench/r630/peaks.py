"""Peak card memory over many switches between reading and writing, sampled every ms. Usage: peaks.py PORT NAME PROMPTS"""
import json, multiprocessing as mp, os, sys, time, urllib.request
mp = mp.get_context("fork")
port, name, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
V = "/sys/class/drm/card1/device/mem_info_vram_used"
def sampler(stop, q):
    fd = os.open(V, os.O_RDONLY); s = []
    while not stop.is_set():
        s.append((time.time(), int(os.pread(fd, 32, 0)) >> 20)); time.sleep(0.001)
    q.put(s)
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare-text.txt")).read()
toks = post("/tokenize", {"content": text[:200000]})["tokens"]
ask = lambda d: post("/completion", {"prompt": toks[:d], "n_predict": 12, "temperature": 0, "ignore_eos": True, "cache_prompt": True})
ask(4096); ask(4696)
stop, q = mp.Event(), mp.Queue(); p = mp.Process(target=sampler, args=(stop, q)); p.start(); time.sleep(0.3)
t = []
for i in range(N):
    t0 = time.time(); ask(5296 + 600 * i); t.append((t0, time.time()))
stop.set(); s = q.get(); p.join()
per = [max(m for x, m in s if a <= x <= b) for a, b in t]; lo = min(per)
wall = sorted(b - a for a, b in t)[len(t) // 2]
print(f"{name}: {N} prompts, {len(s)} samples; peak lowest {lo} highest {max(per)} MiB on the card; more than 100 MiB over the lowest in {sum(m > lo + 100 for m in per)} of {N}; middle time per prompt {wall:.3f} s; peaks {per}")
