"""FORGE benchmark harness — every number in the README comes from here.

Methodology (also printed into the results file):
* greedy decoding (temperature 0) so runs are comparable,
* one warm-up generation per configuration, excluded from results,
* ``runs`` measured repetitions; mean / p50 / p95 reported,
* TTFT includes prompt prefill; decode tok/s excludes the first token,
* memory = process RSS after load + analytical weight bytes,
* quality = perplexity on one fixed paragraph, per precision.

Run:  python -m forge.benchmark --out results/benchmark.json
      python -m forge.benchmark --quick --out results/benchmark-quick.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone

from .engine import DEFAULT_MODEL, GenerationConfig, InferenceEngine
from .metrics import rss_mb, summarize, system_info

PROMPT = "Artificial intelligence will change the world by"
QUALITY_TEXT = (
    "The train arrived at the station early in the morning, and the "
    "passengers hurried across the platform with their bags. Outside, the "
    "city was already awake: buses moved slowly through the traffic, shops "
    "opened their doors, and people stopped for coffee on their way to "
    "work. It was going to be a long day, but the weather was clear and "
    "everyone seemed to be in a good mood. Later that afternoon, we walked "
    "along the river and talked about our plans for the coming year."
)
LONG_CONTEXT_SEED = (
    "In a small coastal city, engineers monitored the storm drains with "
    "sensors that reported water level, flow rate and rainfall every minute. "
)


def _long_prompt(engine: InferenceEngine, target_tokens: int = 256) -> str:
    """Build a prompt of roughly ``target_tokens`` tokens for context scaling."""
    text = LONG_CONTEXT_SEED
    while len(engine._tokenizer(text)["input_ids"]) < target_tokens:
        text += LONG_CONTEXT_SEED
    ids = engine._tokenizer(text)["input_ids"][:target_tokens]
    return engine._tokenizer.decode(ids)


def _measure_generation(engine: InferenceEngine, *, use_cache: bool, runs: int,
                        max_new_tokens: int, prompt: str = PROMPT) -> dict:
    cfg = GenerationConfig(prompt=prompt, max_new_tokens=max_new_tokens,
                           temperature=0.0, use_cache=use_cache)
    engine.generate(GenerationConfig(prompt=prompt, max_new_tokens=8,
                                     temperature=0.0, use_cache=use_cache))  # warm-up
    results = [engine.generate(cfg) for _ in range(runs)]
    return {
        "runs": runs,
        "max_new_tokens": max_new_tokens,
        "prompt_tokens": results[0].prompt_tokens,
        "ttft_ms": summarize([r.ttft_ms for r in results]),
        "decode_tokens_per_sec": summarize([r.decode_tokens_per_sec for r in results]),
        "overall_tokens_per_sec": summarize([r.overall_tokens_per_sec for r in results]),
        "per_token_ms": summarize([r.per_token_ms["mean"] for r in results]),
        "total_ms": summarize([r.total_ms for r in results]),
        "sample_text": results[0].text.strip(),
    }


def run_benchmark(model_id: str = DEFAULT_MODEL, quick: bool = False,
                  runs: int | None = None, max_new_tokens: int | None = None,
                  device: str = "cpu") -> dict:
    runs = runs or (2 if quick else 3)
    max_new_tokens = max_new_tokens or (24 if quick else 48)
    batch_sizes = [1, 4] if quick else [1, 2, 4, 8]
    started = time.perf_counter()

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "device": device,
        "mode": "quick" if quick else "full",
        "methodology": {
            "decoding": "greedy (temperature 0)",
            "warmup": "1 generation of 8 tokens per configuration, excluded",
            "runs_per_configuration": runs,
            "max_new_tokens": max_new_tokens,
            "prompt": PROMPT,
            "ttft": "request start to first generated token (includes prefill)",
            "decode_tokens_per_sec": "(generated-1) / (last_token_time - first_token_time)",
            "memory": "process RSS after model load; weight_mb counts parameter+buffer bytes",
            "quality": "perplexity on one fixed paragraph (lower is better)",
        },
        "system": system_info(),
        "configurations": [],
        "batching": [],
        "context_scaling": [],
    }

    # ---- precision x KV-cache matrix -------------------------------------
    matrix = [("fp32", True, True), ("fp32", False, True), ("fp16", True, True),
              ("int8", True, True), ("int8", True, False)]
    for precision, use_cache, quantize_head in matrix:
        engine = InferenceEngine(model_id, precision=precision, device=device,
                                 quantize_lm_head=quantize_head)
        try:
            info = engine.load().info()
            measured = _measure_generation(engine, use_cache=use_cache, runs=runs,
                                           max_new_tokens=max_new_tokens)
            label = precision + ("" if quantize_head or precision != "int8"
                                 else " (lm_head fp32)")
            report["configurations"].append({
                "name": f"{label} · KV cache {'on' if use_cache else 'off'}",
                "precision": precision,
                "quantize_lm_head": quantize_head if precision == "int8" else None,
                "use_cache": use_cache,
                "weight_mb": info["weight_mb"],
                "rss_after_load_mb": info["rss_after_mb"],
                "load_ms": info["load_ms"],
                "perplexity": round(engine.perplexity(QUALITY_TEXT), 3),
                "quantized_linear_layers": info["quantized_linear_layers"],
                **measured,
            })
            print(f"[forge] {precision} cache={'on' if use_cache else 'off'}: "
                  f"{measured['decode_tokens_per_sec']['mean']} tok/s, "
                  f"TTFT {measured['ttft_ms']['mean']} ms", flush=True)
        except Exception as exc:  # e.g. fp16 unsupported on some CPU builds
            report["configurations"].append({
                "name": f"{precision} · KV cache {'on' if use_cache else 'off'}",
                "precision": precision, "use_cache": use_cache,
                "quantize_lm_head": quantize_head if precision == "int8" else None,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[forge] {precision} failed: {exc}", flush=True)
        finally:
            engine.unload()
            del engine
            gc.collect()

    # ---- batching (fp32, KV cache on) -------------------------------------
    engine = InferenceEngine(model_id, precision="fp32", device=device).load()
    try:
        engine.generate_batch([PROMPT], max_new_tokens=8)  # warm-up
        for size in batch_sizes:
            results = [engine.generate_batch([PROMPT] * size,
                                             max_new_tokens=max_new_tokens)
                       for _ in range(runs)]
            report["batching"].append({
                "batch_size": size,
                "runs": runs,
                "max_new_tokens": max_new_tokens,
                "ttft_ms": summarize([r.ttft_ms for r in results]),
                "aggregate_tokens_per_sec": summarize(
                    [r.aggregate_tokens_per_sec for r in results]),
                "per_sequence_tokens_per_sec": summarize(
                    [r.per_sequence_tokens_per_sec for r in results]),
                "per_step_ms": summarize([r.per_step_ms["mean"] for r in results]),
                "total_ms": summarize([r.total_ms for r in results]),
            })
            print(f"[forge] batch {size}: "
                  f"{report['batching'][-1]['aggregate_tokens_per_sec']['mean']} agg tok/s",
                  flush=True)

        # ---- context-length scaling: where the KV cache earns its keep ----
        for target in ([64, 256] if quick else [16, 64, 256, 512]):
            prompt = _long_prompt(engine, target)
            for use_cache in (True, False):
                measured = _measure_generation(
                    engine, use_cache=use_cache, runs=runs,
                    max_new_tokens=24 if quick else 32, prompt=prompt)
                report["context_scaling"].append({
                    "prompt_tokens": measured["prompt_tokens"],
                    "use_cache": use_cache,
                    "kv_cache_mb_at_prompt": round(
                        engine.kv_cache_bytes(measured["prompt_tokens"]) / (1024 * 1024), 3),
                    "ttft_ms": measured["ttft_ms"],
                    "per_token_ms": measured["per_token_ms"],
                    "decode_tokens_per_sec": measured["decode_tokens_per_sec"],
                })
                print(f"[forge] ctx {measured['prompt_tokens']} cache={use_cache}: "
                      f"{measured['per_token_ms']['mean']} ms/token", flush=True)
        report["model"] = engine.info()
    finally:
        engine.unload()

    report["benchmark_wall_seconds"] = round(time.perf_counter() - started, 1)
    report["rss_final_mb"] = rss_mb()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FORGE benchmark harness")
    parser.add_argument("--model", default=os.environ.get("FORGE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--device", default=os.environ.get("FORGE_DEVICE", "cpu"))
    parser.add_argument("--quick", action="store_true", help="fewer runs/tokens")
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--out", default="results/benchmark.json")
    args = parser.parse_args()

    report = run_benchmark(model_id=args.model, quick=args.quick, runs=args.runs,
                           max_new_tokens=args.max_new_tokens, device=args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[forge] wrote {args.out} in {report['benchmark_wall_seconds']}s")


if __name__ == "__main__":
    main()
