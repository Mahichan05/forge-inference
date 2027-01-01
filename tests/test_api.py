"""API tests with a fake engine — no model download, no PyTorch inference."""
import json

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from forge.engine import BatchResult, GenerationResult, TokenEvent
from forge.metrics import summarize


class FakeEngine:
    model_id = "fake-model"
    precision = "fp32"
    device = "cpu"
    loaded = True
    _lock = __import__("threading").Lock()

    def load(self):
        return self

    def info(self):
        return {"model_id": self.model_id, "precision": self.precision,
                "device": self.device, "parameters_millions": 82.0,
                "weight_mb": 318.5, "kv_cache_kb_per_token": 36.0}

    def generate(self, cfg):
        events = [TokenEvent(i, 100 + i, " tok", (i + 1) * 50.0, 50.0)
                  for i in range(cfg.max_new_tokens)]
        return GenerationResult(
            text=" tok" * cfg.max_new_tokens, prompt_tokens=5,
            generated_tokens=cfg.max_new_tokens, ttft_ms=50.0,
            total_ms=50.0 * cfg.max_new_tokens,
            decode_tokens_per_sec=20.0, overall_tokens_per_sec=19.0,
            per_token_ms=summarize([50.0]), finish_reason="length",
            use_cache=cfg.use_cache, precision=self.precision,
            model_id=self.model_id, token_events=events)

    def stream(self, cfg):
        for i in range(cfg.max_new_tokens):
            yield TokenEvent(i, 100 + i, " tok", (i + 1) * 50.0, 50.0)

    def generate_batch(self, prompts, max_new_tokens, temperature):
        return BatchResult(
            texts=["x"] * len(prompts), batch_size=len(prompts),
            prompt_tokens=5, generated_tokens_per_sequence=max_new_tokens,
            ttft_ms=60.0, total_ms=1000.0,
            aggregate_tokens_per_sec=len(prompts) * max_new_tokens,
            per_sequence_tokens_per_sec=float(max_new_tokens),
            per_step_ms=summarize([50.0]), precision=self.precision,
            model_id=self.model_id)


@pytest.fixture()
def client():
    return TestClient(create_app(engine=FakeEngine()))


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["model_id"] == "fake-model"


def test_model_info(client):
    assert client.get("/api/model").json()["weight_mb"] == 318.5


def test_generate_returns_metrics(client):
    resp = client.post("/api/generate", json={"prompt": "hello", "max_new_tokens": 4})
    assert resp.status_code == 200
    body = resp.json()
    assert body["generated_tokens"] == 4
    assert body["ttft_ms"] == 50.0
    assert body["decode_tokens_per_sec"] == 20.0


def test_generate_validation(client):
    assert client.post("/api/generate", json={"prompt": ""}).status_code == 422
    assert client.post("/api/generate",
                       json={"prompt": "x", "max_new_tokens": 9999}).status_code == 422


def test_stream_sse_events(client):
    resp = client.post("/api/generate/stream",
                       json={"prompt": "hello", "max_new_tokens": 3})
    assert resp.status_code == 200
    events = [json.loads(line[6:]) for line in resp.text.splitlines()
              if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["token", "token", "token", "done"]
    assert events[-1]["generated_tokens"] == 3
    assert events[-1]["decode_tokens_per_sec"] == 20.0


def test_batch_endpoint(client):
    resp = client.post("/api/generate/batch",
                       json={"prompts": ["a", "b"], "max_new_tokens": 8})
    assert resp.status_code == 200
    assert resp.json()["batch_size"] == 2
    assert resp.json()["aggregate_tokens_per_sec"] == 16.0


def test_dashboard_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "FORGE" in resp.text
