# FORGE — LLM Inference Engine

A small, transparent LLM inference engine that **measures** the three classic
serving optimisations instead of just naming them:

- **KV cache** on/off — including how the gap grows with context length
- **Quantization** — fp32 vs fp16 vs int8 dynamic (full and selective)
- **Batching** — aggregate throughput vs per-sequence latency

…with a streaming generation playground, a benchmark harness
(mean / p50 / p95 over repeated runs), TTFT, per-token latency, memory use,
and a perplexity-based quality check for every precision.

Default model: **distilgpt2** (81.9M parameters, 6 layers, 768 hidden,
1024-token context). It downloads once from Hugging Face (~340 MB) and then
runs interactively on a laptop CPU. Any causal LM works via `FORGE_MODEL`,
e.g. `Qwen/Qwen2.5-0.5B-Instruct` on a GPU (see *Honest scope* below).

> Every number in this README was measured by `forge/benchmark.py` on the
> machine described in [Measured results](#measured-results) and is stored
> verbatim in `results/benchmark.json`. Re-run the harness on your machine
> before quoting them anywhere else.

## Quick start (Windows)

Requires Python 3.10+ (3.12 recommended) and ~2 GB free disk.

```powershell
cd forge-inference
py -m venv .venv
.venv\Scripts\activate

:: CPU build of PyTorch first — otherwise pip pulls the multi-GB CUDA build
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python run.py
```

Open <http://127.0.0.1:8000>. The model weights download automatically on
first use (or pre-download with `python scripts\download_model.py`).

Run the benchmark yourself:

```powershell
python -m forge.benchmark --out results\benchmark.json          :: full
python -m forge.benchmark --quick --out results\benchmark.json  :: faster
```

Run the tests:

```powershell
pip install -r requirements-dev.txt
python -m pytest tests\ -q                          :: unit + API tests
set FORGE_RUN_MODEL_TESTS=1 && python -m pytest tests\test_engine_integration.py -q
```

Useful environment variables (see `.env.example`): `FORGE_MODEL`,
`FORGE_PRECISION` (`fp32`|`fp16`|`int8`), `FORGE_DEVICE` (`cpu`|`cuda`),
`FORGE_THREADS`, `FORGE_QUANTIZE_LM_HEAD` (`1`|`0`), `FORGE_PORT`.
Example — int8 serving: `set FORGE_PRECISION=int8 && python run.py`.

### Linux / macOS

Same steps with `python3 -m venv .venv && source .venv/bin/activate`.

### Docker

```bash
docker compose up --build     # http://127.0.0.1:8000
```

## Measured results

Measured 2027-01-01 on a Linux VM (4 vCPUs reported, shared/contended, 7.81 GB RAM, no GPU), Python 3.12.3, PyTorch 2.4.1+cpu, 4 torch threads. Model: `distilgpt2` on CPU. Method: greedy decoding, 1 warm-up generation excluded per configuration, 3 measured runs, prompt *"Artificial intelligence will change the world by"*. Full raw summaries (mean/p50/p95/min/max/stdev) are in `results/benchmark.json`; benchmark wall time was 636s. TTFT varied noticeably between runs on this shared VM, which is why p50/p95 are shown, not just means.

### Precision × KV cache (greedy, 48 new tokens, mean of 3 runs)

| Configuration | Decode tok/s (mean·p50·p95) | TTFT ms | ms/token | Weights MB | Perplexity ↓ |
|---|---|---|---|---|---|
| fp32 · KV cache on | 10.7 · 10.2 · 12.1 | 129 · 163 · 195 | 95 · 98 · 105 | 318.5 | 17.94 |
| fp32 · KV cache off | 4.6 · 4.6 · 4.6 | 150 · 159 · 200 | 219 · 218 · 223 | 318.5 | 17.94 |
| fp16 · KV cache on | 2.8 · 2.8 · 2.9 | 1631 · 1623 · 1707 | 355 · 359 · 361 | 162.2 | 17.93 |
| int8 · KV cache on | 51.5 · 48.6 · 57.0 | 7 · 7 · 7 | 20 · 21 · 21 | 233.8 | 239.17 |
| int8 (lm_head fp32) · KV cache on | 21.3 · 21.2 · 22.1 | 97 · 75 · 187 | 47 · 47 · 49 | 197.0 | 29.09 |

### Batching (fp32, KV cache on)

| Batch size | Aggregate tok/s (mean·p50·p95) | Per-sequence tok/s | TTFT ms | ms/step |
|---|---|---|---|---|
| 1 | 11.5 · 11.7 · 12.0 | 11.5 · 11.7 · 12.0 | 118 · 89 · 171 | 87 · 86 · 93 |
| 2 | 28.6 · 29.0 · 30.0 | 14.3 · 14.5 · 15.0 | 159 · 186 · 193 | 68 · 66 · 74 |
| 4 | 46.0 · 46.8 · 49.3 | 11.5 · 11.7 · 12.3 | 202 · 202 · 215 | 85 · 83 · 93 |
| 8 | 79.0 · 80.0 · 80.4 | 9.9 · 10.0 · 10.1 | 282 · 303 · 310 | 97 · 95 · 101 |

### Context-length scaling (fp32)

| Prompt tokens | KV cache | Cache size MB | TTFT ms (mean·p50·p95) | ms/token | Decode tok/s |
|---|---|---|---|---|---|
| 16 | on | 0.56 | 140 · 158 · 160 | 86 · 85 · 90 | 11.71 · 11.82 · 12.28 |
| 16 | off | 0.56 | 124 · 98 · 170 | 198 · 201 · 203 | 5.06 · 4.98 · 5.24 |
| 64 | on | 2.25 | 319 · 293 · 366 | 84 · 85 · 85 | 11.84 · 11.81 · 11.93 |
| 64 | off | 2.25 | 298 · 287 · 370 | 377 · 368 · 394 | 2.65 · 2.71 · 2.72 |
| 256 | on | 9.00 | 997 · 1012 · 1080 | 88 · 87 · 90 | 11.38 · 11.48 · 11.53 |
| 256 | off | 9.00 | 1060 · 1007 · 1184 | 1088 · 1093 · 1105 | 0.92 · 0.91 · 0.94 |
| 512 | on | 18.00 | 1927 · 1976 · 2004 | 88 · 88 · 90 | 11.35 · 11.38 · 11.57 |
| 512 | off | 18.00 | 1902 · 1877 · 2115 | 2072 · 2076 · 2078 | 0.48 · 0.48 · 0.48 |

### What the numbers say

- **KV cache: 2.3× decode throughput** on a short prompt
  (10.7 vs 4.6 tok/s), and the gap is context-dependent:
  at a 512-token prompt, per-token latency is 88 ms with cache vs
  2072 ms without (**23×**), for an 18 MB cache.
  With the cache, ms/token is essentially flat (~85–88 ms) from 16 to 512 prompt tokens;
  without it, it climbs roughly linearly. TTFT still grows with prompt length in both cases
  (prefill is real work) — the cache only removes *repeated* work.
- **int8 (full) is the fastest (51.5 tok/s, 4.8× fp32) and the quality
  cost is severe**: perplexity 17.9 → 239, and greedy output degenerates into repetition.
  Quantizing the LM head is the main culprit.
- **Selective int8 (LM head kept fp32) is the usable middle ground**:
  21.3 tok/s (2.0× fp32), weights 318 → 197 MB,
  perplexity 17.9 → 29.1. Still a real quality cost — reported, not hidden.
  Note full int8 weights (234 MB) are *larger* than selective (197 MB): the fp32 input
  embedding must stay for token lookup, so a quantized LM head is an extra copy, not a replacement.
- **fp16 on this CPU is a trap**: half the weight bytes (162 MB) and identical quality
  (perplexity 17.93 vs 17.94), but 3.8× *slower* than fp32
  (2.8 tok/s, TTFT 1631 ms) because this CPU has no fast fp16 matmul path.
  On a GPU this ranking reverses — measure on the target hardware, never assume.
- **Batching scales aggregate throughput 6.9×** (batch 1 → 8:
  11.5 → 79.0 aggregate tok/s) while per-sequence throughput only falls
  11.5 → 9.9 tok/s; the visible cost is TTFT
  (118 → 282 ms mean). Weight reads are amortised across sequences, exactly as theory predicts.
- Process RSS in `benchmark.json` was measured sequentially in one process, so later
  configurations inherit allocator-retained memory from earlier ones; weight MB is the
  cleaner per-configuration memory figure.

## Architecture

```
forge-inference/
├── forge/
│   ├── engine.py      # measured decode loop: prefill/decode, KV cache switch,
│   │                  # fp32/fp16/int8 loading, batching, perplexity, memory
│   ├── benchmark.py   # harness: warm-up + repeated runs, mean/p50/p95, JSON out
│   └── metrics.py     # percentile/summary statistics, RSS, system info
├── backend/
│   └── app.py         # FastAPI: /api/generate, /api/generate/stream (SSE),
│                      # /api/generate/batch, /api/benchmark/*, /api/model
├── frontend/          # zero-build dark dashboard (HTML/CSS/vanilla JS + canvas
│                      # charts) served by the backend — no Node needed
├── tests/             # metrics + API (fake engine) + real-model integration
├── scripts/download_model.py
├── results/benchmark.json   # the measured numbers behind this README
├── run.py             # python run.py  →  http://127.0.0.1:8000
├── Dockerfile / docker-compose.yml / render.yaml
└── requirements.txt / requirements-dev.txt
```

**Why a hand-written decode loop?** `model.generate()` hides exactly the
things this project exists to show. FORGE runs prefill and decode itself:
with the cache on, each decode step feeds only the newest token and reuses
stored keys/values; with it off, the full sequence is re-run every token.
Every token is timestamped, which is what makes TTFT, per-token latency and
live tok/s honest measurements rather than estimates.

**A quantization gotcha worth knowing:** GPT-2-family models store their
projections as `Conv1D`, not `nn.Linear`, and PyTorch's
`quantize_dynamic` only rewrites `nn.Linear` — so naive "int8 quantization"
silently does nothing. FORGE converts `Conv1D → Linear` (transposing the
weight) first, then quantizes, and reports how many layers were actually
quantized (25 including the LM head, 24 without it).

**API summary**

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness, model/precision/device, loaded? |
| `GET /api/model` | parameters, weight MB, KV-cache KB/token, load time, RSS |
| `GET /api/system` | platform, torch version, threads, RAM |
| `POST /api/generate` | one generation + full metrics JSON |
| `POST /api/generate/stream` | SSE: one event per token, then a `done` summary |
| `POST /api/generate/batch` | N prompts, aggregate + per-sequence throughput |
| `GET /api/benchmark/results` | saved `results/benchmark.json` |
| `POST /api/benchmark/run` | run harness now (`{"quick": true}`), saves results |

Requests to one engine are serialised with a lock (one model instance);
batching is exposed explicitly instead of hidden request coalescing.

## Demo order (5 minutes)

1. **Playground, defaults** — generate, point at the live tok/s meter, the
   per-token latency bars (first blue bar = prefill/TTFT) and the stat row.
2. **KV cache off, same prompt** — slower; then paste a long paragraph as the
   prompt and repeat on/off: the gap explodes with context length.
3. **Benchmark charts** — throughput by configuration, then memory and
   perplexity side by side: int8 is faster and smaller, and here is exactly
   what it costs in quality; selective int8 (LM head in fp32) is the middle
   ground.
4. **Batching chart** — aggregate tok/s climbs with batch size while
   per-sequence tok/s falls: the serving trade-off in one picture.
5. **Context scaling chart** — ms/token flat with cache, climbing without.
6. **Code** — `forge/engine.py` decode loop (cache branch vs no-cache
   branch), then the Conv1D→Linear conversion before quantization.
7. **Re-run live (optional)** — "Run quick benchmark" button, or
   `python -m forge.benchmark --quick` in a terminal.

## Viva Q&A

**What is the KV cache and why does it help?**
In attention, every token needs keys and values of all previous tokens.
Without a cache, generating token *t* recomputes K/V for the whole prefix,
so per-token cost grows linearly with context (total cost quadratic). The
cache stores K/V per layer as they are computed; decode then processes only
the newest token. Cost: memory — here 2 × 6 layers × 768 hidden × 4 bytes =
**36 KB per token** in fp32, so a 1024-token context needs ~36 MB of cache.

**TTFT vs throughput — why report both?**
TTFT (time to first token) is dominated by prefill over the prompt and is
what a user *feels* as responsiveness. Decode throughput (tok/s after the
first token) decides how fast the rest streams. A system can be great at one
and poor at the other (large batching hurts TTFT/latency, helps aggregate
throughput), so FORGE reports both, plus per-token latency p50/p95.

**Why is decode memory-bandwidth bound?**
Each decode step does one matrix-vector pass over all weights for a single
token: ~82M weights must be read from RAM to produce one token, while the
arithmetic per weight is tiny. So tok/s ≈ memory bandwidth ÷ weight bytes —
which is exactly why shrinking weights (int8) speeds decode up, and why
batching helps (weights read once serve many sequences).

**fp16 vs int8 on CPU?**
fp16 halves weight bytes but most CPUs have no fast fp16 matmul path, so it
can be *slower* than fp32 (measured here — see table). Int8 dynamic
quantization stores weights in 8 bits and uses integer kernels (FBGEMM /
QNNPACK via PyTorch), so it is both smaller and faster on CPU, at some
accuracy cost. On a GPU the ranking flips: fp16 tensor cores are fast, and
int8 needs specialised kernels.

**What does dynamic quantization quantize?**
Weights are quantized ahead of time (per-channel int8); activations are
quantized dynamically at runtime per batch. No calibration dataset is
needed, unlike static quantization. FORGE also offers selective quantization
(keep the LM head — the 768×50257 vocabulary projection — in fp32) because
quantizing it is the single biggest quality hit and, being tied to the input
embedding, it does not even save the embedding memory.

**How do you know quantization hurt quality, and by how much?**
Perplexity on one fixed paragraph, per precision (lower is better), reported
next to the speed/memory numbers. Speed without a quality number is
marketing; FORGE always shows both.

**What does batching trade off?**
Aggregate throughput up (weight reads amortised), per-sequence latency and
TTFT worse (each step does more work, sequences wait for each other). Real
serving systems add continuous batching, paged KV cache (vLLM) and
speculative decoding on top of these basics.

**Why greedy decoding for benchmarks?**
Determinism: same prompt → same tokens every run, so timing differences are
attributable to the configuration, not sampling luck. It also lets the tests
assert that KV-cache on/off and batch/single produce *identical* text — the
cache is a pure optimisation and must not change the maths.

**How would this scale to a 7B model?**
The same levers, with memory as the hard wall: 7B in fp16 is ~14 GB of
weights plus KV cache, so you need a bigger GPU or 4-bit quantization
(GPTQ/AWQ/GGUF), and a real serving stack (vLLM/TensorRT-LLM) for paged
attention and continuous batching. FORGE is the measurable miniature of that
stack, not a replacement for it.

## Honest scope and limits

- **CPU numbers only.** All results above were measured on the VM described
  in the benchmark header (shared vCPUs — a desktop CPU will typically be
  faster). No GPU numbers are claimed anywhere in this project.
- **GTX 960 (4 GB) expectations — unmeasured.** distilgpt2 fits trivially in
  fp16 (~162 MB weights). `Qwen2.5-0.5B-Instruct` in fp16 is ~1 GB of
  weights plus KV cache, so it should also fit in 4 GB; whether a current
  PyTorch CUDA build still supports the GTX 960's Maxwell architecture
  (sm_52) must be checked on the machine — older torch 2.4.x + CUDA 12.1 is
  the safer bet, and CPU remains the verified path. Expect GPU decode to be
  latency-bound by kernel launches at batch 1 for such a small model; the
  win shows up mainly with batching. None of this was measured here.
- **distilgpt2 is a 2019-era 82M model.** Its text quality is weak and
  greedy decoding loops; the playground defaults to temperature 0.7 +
  repetition penalty for that reason. The point of FORGE is the inference
  mechanics, which are identical for modern models.
- **Single model instance, serialised requests.** No continuous batching,
  no paged attention, no speculative decoding, no multi-GPU. Those are the
  named next steps, not hidden features.
- **fp16 on CPU** may be slow or unsupported on some builds; the harness
  records an error entry instead of crashing if so.
- **Deployment:** Docker works anywhere with ≥2 GB RAM. Render's free tier
  (512 MB) will OOM — `render.yaml` asks for a standard instance and int8.
  Vercel cannot host this backend (serverless, no long-lived process); it
  could only serve a static copy of the frontend pointed at a backend
  hosted elsewhere.
- Model weights are **not** in the zip/repo; they download from Hugging Face
  on first run (~340 MB for distilgpt2).

## Tests

Measured on this VM: **11 passed, 4 skipped** for the default suite
(metrics + API with a fake engine + dashboard serving), and **4 passed** for the
real-model integration suite (`FORGE_RUN_MODEL_TESTS=1`), which asserts greedy
determinism, KV-cache on/off producing identical text, batch matching single
generation, and int8 actually quantizing layers and shrinking weights.

## License / model credit

Code: MIT-style, free to use for learning and portfolio. Model:
[distilgpt2](https://huggingface.co/distilbert/distilgpt2) by DistilBERT
team / Hugging Face, distilled from OpenAI's GPT-2.
