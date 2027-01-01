"""FORGE API server.

Endpoints
---------
GET  /                         dashboard (static frontend)
GET  /api/health               liveness + whether the model is loaded
GET  /api/model                model / precision / memory information
GET  /api/system               machine the server is running on
POST /api/generate             one generation, full metrics in the response
POST /api/generate/stream      Server-Sent Events, one event per token
POST /api/generate/batch       several prompts, aggregate throughput metrics
GET  /api/benchmark/results    last saved benchmark (results/benchmark.json)
POST /api/benchmark/run        run the harness now ({"quick": true|false})

Configuration via environment: FORGE_MODEL, FORGE_PRECISION (fp32|fp16|int8),
FORGE_DEVICE (cpu|cuda), FORGE_THREADS, FORGE_QUANTIZE_LM_HEAD (1|0).
"""
from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from forge.engine import DEFAULT_MODEL, GenerationConfig, InferenceEngine
from forge.metrics import system_info

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
RESULTS_FILE = ROOT / "results" / "benchmark.json"


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    use_cache: bool = True
    seed: Optional[int] = 42
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.0)


class BatchRequest(BaseModel):
    prompts: list[str] = Field(min_length=1, max_length=16)
    max_new_tokens: int = Field(default=32, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class BenchmarkRequest(BaseModel):
    quick: bool = True


def engine_from_env() -> InferenceEngine:
    return InferenceEngine(
        model_id=os.environ.get("FORGE_MODEL", DEFAULT_MODEL),
        precision=os.environ.get("FORGE_PRECISION", "fp32"),
        device=os.environ.get("FORGE_DEVICE", "cpu"),
        threads=int(os.environ["FORGE_THREADS"]) if os.environ.get("FORGE_THREADS") else None,
        quantize_lm_head=os.environ.get("FORGE_QUANTIZE_LM_HEAD", "1") != "0",
    )


def create_app(engine: Optional[InferenceEngine] = None) -> FastAPI:
    app = FastAPI(title="FORGE — LLM Inference Engine", version="1.0.0")
    app.state.engine = engine or engine_from_env()
    app.state.benchmark_lock = threading.Lock()

    def get_engine() -> InferenceEngine:
        return app.state.engine

    @app.get("/api/health")
    def health():
        eng = get_engine()
        return {"status": "ok", "model_id": eng.model_id,
                "precision": eng.precision, "device": eng.device,
                "model_loaded": eng.loaded}

    @app.get("/api/model")
    async def model_info():
        return await run_in_threadpool(lambda: get_engine().load().info())

    @app.get("/api/system")
    def system():
        return system_info()

    @app.post("/api/generate")
    async def generate(req: GenerateRequest):
        cfg = GenerationConfig(**req.model_dump())
        result = await run_in_threadpool(get_engine().generate, cfg)
        return result.public_dict()

    @app.post("/api/generate/stream")
    async def generate_stream(req: GenerateRequest):
        cfg = GenerationConfig(**req.model_dump())
        eng = get_engine()

        def events():
            # Generation runs in its own thread feeding a queue. If the
            # client disconnects mid-stream, that thread still finishes the
            # (bounded) generation and releases the engine lock, instead of
            # an abandoned generator holding the lock forever.
            collected = []
            token_queue: queue.Queue = queue.Queue()

            def produce():
                try:
                    with eng._lock:
                        for event in eng.stream(cfg):
                            token_queue.put(event)
                except Exception as exc:  # forwarded to the client below
                    token_queue.put(exc)
                finally:
                    token_queue.put(None)

            threading.Thread(target=produce, daemon=True).start()
            try:
                while True:
                    event = token_queue.get()
                    if event is None:
                        break
                    if isinstance(event, Exception):
                        raise event
                    if True:
                        collected.append(event)
                        payload = {"type": "token", "index": event.index,
                                   "text": event.text,
                                   "elapsed_ms": round(event.elapsed_ms, 2),
                                   "step_ms": round(event.step_ms, 2)}
                        yield f"data: {json.dumps(payload)}\n\n"
                if collected:
                    ttft = collected[0].elapsed_ms
                    total = collected[-1].elapsed_ms
                    span = (total - ttft) / 1000.0
                    summary = {
                        "type": "done",
                        "generated_tokens": len(collected),
                        "ttft_ms": round(ttft, 2),
                        "total_ms": round(total, 2),
                        "decode_tokens_per_sec": round(
                            (len(collected) - 1) / span, 2) if span > 0 else 0.0,
                        "use_cache": cfg.use_cache,
                        "precision": eng.precision,
                        "model_id": eng.model_id,
                    }
                    yield f"data: {json.dumps(summary)}\n\n"
            except Exception as exc:  # surface errors to the dashboard
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.post("/api/generate/batch")
    async def generate_batch(req: BatchRequest):
        result = await run_in_threadpool(
            get_engine().generate_batch, req.prompts, req.max_new_tokens,
            req.temperature)
        return result.public_dict()

    @app.get("/api/benchmark/results")
    def benchmark_results():
        if not RESULTS_FILE.exists():
            raise HTTPException(
                status_code=404,
                detail="No benchmark results yet. Run: python -m forge.benchmark "
                       "--out results/benchmark.json (or POST /api/benchmark/run)")
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))

    @app.post("/api/benchmark/run")
    async def benchmark_run(req: BenchmarkRequest):
        if not app.state.benchmark_lock.acquire(blocking=False):
            raise HTTPException(status_code=409,
                                detail="A benchmark is already running")
        try:
            from forge.benchmark import run_benchmark

            eng = get_engine()
            report = await run_in_threadpool(
                run_benchmark, eng.model_id, req.quick, None, None, eng.device)
            RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            RESULTS_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report
        finally:
            app.state.benchmark_lock.release()

    if FRONTEND.exists():
        app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

        @app.get("/")
        def index():
            return FileResponse(FRONTEND / "index.html")

    return app


app = create_app()
