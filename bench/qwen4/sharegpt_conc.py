#!/usr/bin/env python3
"""ShareGPT concurrency sweep against any OpenAI-compatible server (DGPP, vLLM, ...).

  BASE_URL=http://127.0.0.1:18080 SHAREGPT_JSON=ShareGPT_V3_unfiltered_cleaned_split.json \
      python3 sharegpt_conc.py 64 512 1,2,3,4,5,6,7,8 results.jsonl

Arguments: number of prompts, max_tokens, comma-separated concurrency levels, output .jsonl (one row per level).

The prompts are the first human turn of ShareGPT V3 conversations (anon8231489123/ShareGPT_Vicuna_unfiltered),
shuffled with a fixed seed and filtered to 40-3000 characters, so every run and every engine sees the same prompts.
Requests are streamed at temperature 0. Output tokens include the model's thinking tokens. TTFT is the time to the
first streamed chunk that carries any text (content, reasoning_content or reasoning). Per-stream speed is
(completion_tokens - 1) / (time after the first token). Needs aiohttp.
"""
import asyncio, json, os, random, statistics as st, sys, time

import aiohttp

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "Qwen4-35B-A3B")
DATA = os.environ.get("SHAREGPT_JSON", "ShareGPT_V3_unfiltered_cleaned_split.json")
N = int(sys.argv[1]); MAXTOK = int(sys.argv[2]); LEVELS = [int(x) for x in sys.argv[3].split(",")]; OUT = sys.argv[4]

data = json.load(open(DATA))
rnd = random.Random(1234)
rnd.shuffle(data)
prompts = []
for d in data:
    c = d.get("conversations") or []
    if len(c) >= 2 and c[0]["from"] == "human" and c[1]["from"] == "gpt":
        p = c[0]["value"].strip()
        if 40 <= len(p) <= 3000:
            prompts.append(p)
    if len(prompts) >= N:
        break
del data


async def one(sess, p):
    body = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": MAXTOK,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); ttft = None; usage = None
    try:
        async with sess.post(BASE_URL + "/v1/chat/completions", json=body) as r:
            if r.status != 200:
                return {"err": f"{r.status} {(await r.text())[:120]}"}
            async for line in r.content:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                s = line[5:].strip()
                if s == b"[DONE]":
                    break
                j = json.loads(s)
                if j.get("usage"):
                    usage = j["usage"]
                ch = j.get("choices") or []
                if ch and ttft is None:
                    dl = ch[0].get("delta") or {}
                    if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                        ttft = time.perf_counter() - t0
    except Exception as e:
        return {"err": repr(e)}
    return {"ttft": ttft, "lat": time.perf_counter() - t0,
            "pt": (usage or {}).get("prompt_tokens"), "ct": (usage or {}).get("completion_tokens")}


async def level(c):
    sem = asyncio.Semaphore(c)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800),
                                     connector=aiohttp.TCPConnector(limit=0)) as sess:
        async def run(p):
            async with sem:
                return await one(sess, p)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[run(p) for p in prompts])
        wall = time.perf_counter() - t0
    ok = [r for r in res if "err" not in r and r["ct"]]
    errs = [r["err"] for r in res if "err" in r]
    ct = sum(r["ct"] for r in ok); pt = sum(r["pt"] or 0 for r in ok)
    per = [(r["ct"] - 1) / max(r["lat"] - (r["ttft"] or 0), 1e-6) for r in ok if r["ct"] > 1]
    tt = sorted(r["ttft"] for r in ok if r["ttft"])
    row = {"concurrency": c, "requests": len(res), "ok": len(ok), "errors": len(errs), "wall_s": round(wall, 1),
           "prompt_tokens": pt, "completion_tokens": ct, "out_tok_s_total": round(ct / wall, 1),
           "per_stream_tok_s_mean": round(st.mean(per), 1) if per else None,
           "ttft_ms_median": round(1000 * st.median(tt)) if tt else None,
           "ttft_ms_p95": round(1000 * tt[int(0.95 * (len(tt) - 1))]) if tt else None, "err_sample": errs[:2]}
    print(json.dumps(row), flush=True)
    open(OUT, "a").write(json.dumps(row) + "\n")


async def main():
    print(f"{len(prompts)} prompts, max_tokens {MAXTOK}, {BASE_URL}", flush=True)
    for c in LEVELS:
        await level(c)


asyncio.run(main())
