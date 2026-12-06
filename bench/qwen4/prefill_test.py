#!/usr/bin/env python3
"""Long-prompt prefill speed: one request at a time, max_tokens=1, fresh text each time (no prefix-cache hits).

  BASE_URL=http://127.0.0.1:18080 SHAREGPT_JSON=ShareGPT_V3_unfiltered_cleaned_split.json python3 prefill_test.py

Prompts are built by concatenating ShareGPT assistant replies up to about 1k, 2k, 4k, 8k, 16k and 32k tokens (the real
token count is read back from the server's usage block). Prefill tok/s = prompt_tokens / wall time of the request, so it
includes the one generated token and the HTTP round trip (DGPP's own prompt_ms timing is 10-20 ms lower per request).
"""
import glob, json, os, random, time, urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "Qwen4-35B-A3B")
DATA = os.environ.get("SHAREGPT_JSON", "ShareGPT_V3_unfiltered_cleaned_split.json")

data = json.load(open(DATA)); rnd = random.Random(99); rnd.shuffle(data)
texts = []
for d in data[:20000]:
    for c in d.get("conversations") or []:
        if c["from"] == "gpt" and len(c["value"]) > 200:
            texts.append(c["value"])
del data


def request(text):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text + "\n\nReply with the single word OK."}],
            "max_tokens": 1, "temperature": 0}
    t = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(BASE_URL + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=600)
    d = json.load(r)
    return time.perf_counter() - t, d["usage"]["prompt_tokens"]


i = 0
for target in (1000, 2000, 4000, 8000, 16000, 32000):
    for _ in range(2):
        s = ""
        while len(s) < target * 4:
            s += texts[i % len(texts)] + "\n\n"
            i += 1
        wall, pt = request(s)
        print(json.dumps({"target": target, "prompt_tokens": pt, "wall_s": round(wall, 2),
                          "prefill_tok_s": round(pt / wall)}), flush=True)
