#!/usr/bin/env python3
"""Six facts hidden in program text at different depths, asked for at the end, plus a short summary; greedy.
Usage: facts.py PORT NAME OUTDIR DEPTH"""
import hashlib, json, os, sys, urllib.request
port, name, out, depth = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
def post(p, b, t=1500):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{p}", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare-text.txt")).read()
t = post("/detokenize", {"tokens": post("/tokenize", {"content": t[:depth*6]})["tokens"][:depth]})["content"]
F = [(.05, "The spare key of the boathouse hangs behind the blue lantern.", "blue lantern"), (.22, "The meeting about the bridge was moved to 14:35.", "14:35"),
     (.40, "The green crate weighs 73 kilograms.", "73"), (.57, "The ferry to Marstrand is named Havsulan.", "Havsulan"),
     (.74, "The password of the greenhouse door is walnut-52.", "walnut-52"), (.92, "The violin was repaired by Ottilia Brandt.", "Ottilia")]
for at, f, _ in reversed(F):
    i = t.index("\n", int(len(t)*at)); t = t[:i] + "\n\n" + f + "\n" + t[i:]
q = ("Answer in one line each, from the text above: 1. Where does the spare key of the boathouse hang? 2. To what time was the meeting about the bridge moved? "
     "3. How much does the green crate weigh? 4. What is the ferry to Marstrand called? 5. What is the password of the greenhouse door? 6. Who repaired the violin? "
     "Then describe in about 100 words what the program text does.")
d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": t + "\n\n" + q}], "max_tokens": 450, "temperature": 0, "cache_prompt": False,
         "chat_template_kwargs": {"enable_thinking": False}})
m = d["choices"][0]["message"]; a = (m.get("reasoning_content") or "") + (m.get("content") or ""); x = d.get("timings", {})
open(f"{out}/answer-{name}-{depth}.txt", "w").write(a)
miss = [k for _, _, k in F if k not in a]
print(json.dumps({"arm": name, "facts": f"{6-len(miss)}/6", "missed": miss, "prompt": d["usage"]["prompt_tokens"], "read_tps": round(x.get("prompt_per_second", 0), 1),
                  "write_tps": round(x.get("predicted_per_second", 0), 1), "draft": [x.get("draft_n_accepted"), x.get("draft_n")], "sha": hashlib.sha256(a.encode()).hexdigest()[:12]}))
