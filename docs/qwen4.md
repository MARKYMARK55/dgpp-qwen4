# Qwen4-35B-A3B on DGPP

This fork of [HawkBearPig/dgpp](https://github.com/HawkBearPig/dgpp) serves **Qwen4-35B-A3B** (`qwen4_moe`, the RadixArk
NVFP4 checkpoint) on one DGX Spark (GB10). It is four small commits on top of upstream `e2830d2b`, each with a unit test,
plus a deploy template and the benchmark client and results used below. Nothing here has been proposed upstream.

Status: the model loads, answers correctly and serves concurrent requests. It is **not** a finished port: see
[Limits](#limits).

## What changed

Qwen4-35B-A3B has the same 238 tensor-name patterns as Qwen3.8-Flash-Next (`qwen4_exp`), which DGPP already serves, and
only the sizes differ, so the model is mapped onto that family.

| Commit | Change |
|---|---|
| `qwen: serve Qwen4-35B-A3B (qwen4_moe) as the Flash-Next family` | Architecture detection accepts `Qwen4Moe*` / `qwen4_moe`, the text config accepts `qwen4_moe_text`. Test checks the 30 linear-attention + 10 full-attention layers, 256 experts / 8 active, 1M context, MTP layer and hyper-connection width. |
| `qwen: read the Qwen4 n-gram table scale as F32` | The FP8 n-gram embedding table's per-tensor `weight_scale` is an F32 scalar in this checkpoint and BF16 in Flash-Next. Binding and loader follow the model type. |
| `chat template: comments are plain text, plus sort and dict.get` | The checkpoint's Jinja template was refused three ways: an apostrophe inside a `{# comment #}` opened a quote and hid the close ("unterminated tag"), `sort(attribute=...)` was not a known filter, and `message.get(...)` on a dict was "a non-callable value". Each has a test that fails without the change. |
| `deploy: single-GB10 cluster template` | `deploy/cluster_qwen4-35b-a3b_nvfp4-radixark_w1.example.json`. |

Unit tests (run with the GPU hidden, because some arena tests call `cudaMalloc`):
`CUDA_VISIBLE_DEVICES=-1 ./build-release/unit_tests` gave 564 tests, 0 failed, 536 passed, 28 skipped.

## Run it

```bash
# build (add -DDGPP_ENABLE_VIDEO=OFF if FFmpeg development libraries are missing; OpenSSL headers are required)
cmake --preset release -S . -B build-release -DDGPP_ENABLE_VIDEO=OFF
cmake --build build-release -j --target dgpp_serve_app

# the checkpoint keeps its tokenizer and chat template in tokenizer-compat/; DGPP looks for them at the snapshot root.
# Build an overlay cache of symlinks (the real cache is only read):
REAL=$(ls -d ~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/*/); REAL=${REAL%/}
OV=$PWD/dgpp-qwen4-hf/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4; REV=$(basename "$REAL")
mkdir -p "$OV/refs" "$OV/snapshots/$REV"; echo -n "$REV" > "$OV/refs/main"
for f in "$REAL"/*; do [ "$(basename "$f")" = tokenizer-compat ] || ln -s "$f" "$OV/snapshots/$REV/$(basename "$f")"; done
for n in tokenizer.json vocab.json merges.txt chat_template.jinja; do ln -sf "$REAL/tokenizer-compat/$n" "$OV/snapshots/$REV/$n"; done

# serve (HF_HUB_CACHE=$PWD/dgpp-qwen4-hf/hub in your env file; see deploy/ for the other settings)
DGPP_ENV_FILE=./qwen4.env scripts/dgpp-cluster up --config deploy/cluster_qwen4-35b-a3b_nvfp4-radixark_w1.example.json
```

The template uses MTP depth 1, `max_concurrency` 8, a 262,144-token KV pool and binds `127.0.0.1:18080`. The model takes
about 42 GiB of the Spark's unified memory.

## Benchmarks

One GB10 (DGX Spark, 121 GiB unified memory, driver 580.173.02), same box, same checkpoint
(`RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3`), same prompts, same client. MTP depth 1 on both engines, no DFlash2.
vLLM is the official `vllm/vllm-openai:qwen4-arm64-cu132` image with
[prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) and its speculative
config swapped for MTP1. The engines were run one at a time, never together.

Workload: 64 ShareGPT prompts (first human turn, 40 to 3000 characters, about 133 prompt tokens on average), streamed,
temperature 0, `max_tokens` 512, so replies average about 500 tokens (thinking tokens included). 64 of 64 requests
succeeded at every level on both engines.

| Concurrency | vLLM total tok/s | DGPP total tok/s | vLLM per stream | DGPP per stream | vLLM TTFT median / p95 (ms) | DGPP TTFT median / p95 (ms) |
|---|---|---|---|---|---|---|
| 1 | 70.1 | 60.1 | 71.1 | 61.0 | 82 / 151 | 102 / 203 |
| 2 | 117.0 | 102.1 | 59.6 | 51.9 | 121 / 207 | 128 / 228 |
| 3 | 146.0 | 128.9 | 49.5 | 44.0 | 138 / 213 | 128 / 229 |
| 4 | 172.8 | 150.1 | 45.0 | 38.6 | 158 / 273 | 152 / 253 |
| 5 | 197.1 | 158.6 | 41.1 | 33.0 | 161 / 237 | 154 / 252 |
| 6 | 210.1 | 177.7 | 36.6 | 31.1 | 178 / 263 | 178 / 254 |
| 7 | 234.6 | 195.8 | 34.6 | 28.7 | 188 / 247 | 179 / 279 |
| 8 | 244.5 | 209.2 | 31.9 | 27.3 | 202 / 317 | 203 / 304 |

DGPP runs at 80 to 89% of vLLM's decode speed at every level here. DGPP rows 1 to 3 come from the first sweep with
`max_concurrency` 4; rows 4 to 8 are from a second sweep with it at 8. (With the limit left at 4, levels 5 to 8 only
queued: 144.6, 150.4, 146.9 and 148.9 tok/s total, with time to first token rising to about 14 s.)

Prefill, one request at a time, fresh text each time (`bench/qwen4/prefill_test.py`), prefill tok/s:

| Prompt tokens | vLLM | DGPP |
|---|---|---|
| about 1.3 to 1.5k | 3,060 to 3,330 | 2,760 to 2,820 |
| about 3.6 to 4.2k | 3,420 to 3,690 | 3,090 to 3,220 |
| about 13 to 15k | 3,380 to 3,540 | 3,310 to 3,320 |
| about 27 to 29k | 3,500 to 3,550 | 3,240 to 3,250 |

For reference, the NVIDIA forum thread on Qwen4 reports about 70 tok/s single stream, 252.6 tok/s at 8 concurrent and
4.5k tok/s prefill for a tuned vLLM MTP1 setup (a patched image with NVFP4 KV cache). The vLLM run above is the
unpatched public image, and the forum workload differs, so treat the comparison as indicative.

Reproduce:

```bash
BASE_URL=http://127.0.0.1:18080 SHAREGPT_JSON=ShareGPT_V3_unfiltered_cleaned_split.json \
  python3 bench/qwen4/sharegpt_conc.py 64 512 1,2,3,4,5,6,7,8 out.jsonl
```

Raw rows are in `bench/qwen4/results/`. The DGPP sweeps were run with earlier copies of the client whose first-token check
accepted `content` and `reasoning_content`; the vLLM sweep also accepts `reasoning` (vLLM's field name). The client here
is the final version of both.

## Limits

- One sweep per level, 64 prompts: no repeats, so small differences are noise.
- Speculative decoding is the model's built-in MTP head at depth 1. The DFlash2 drafter is not supported, and the forum's
  best numbers use it.
- Not tested: tool calling, output quality or accuracy benchmarks, prompts longer than about 29k tokens, the vision
  tower, and two-Spark setups.
- Logprobs: `/v1/completions` returns them, and chat completions return them for the answer tokens, but **not for
  reasoning tokens** (a 37-token reply with 35 reasoning tokens returned one entry). With thinking off every token has one.
