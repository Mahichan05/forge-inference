"""FORGE inference engine.

A deliberately transparent decode loop built on PyTorch + Hugging Face
Transformers. Instead of calling ``model.generate()`` (which hides the
interesting parts), FORGE runs prefill and decode itself so it can:

* switch the KV cache on/off and measure exactly what it saves,
* stream every token with its own timestamp (TTFT, per-token latency),
* run the same weights in fp32 / fp16 / int8-dynamic-quantized form,
* batch several prompts through one set of weights and measure the
  throughput/latency trade-off.

Default model is ``distilgpt2`` (82M parameters): small enough to download
quickly and to run interactively on a laptop CPU, large enough that the
optimisations above produce clearly measurable differences. Any causal LM
on the Hugging Face Hub works via ``FORGE_MODEL`` — e.g.
``Qwen/Qwen2.5-0.5B-Instruct`` on a GPU with >= 2 GB free VRAM.
"""
from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

from .metrics import rss_mb, summarize

PRECISIONS = ("fp32", "fp16", "int8")
DEFAULT_MODEL = "distilgpt2"


@dataclass
class GenerationConfig:
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.0          # 0 = greedy (deterministic, benchmarkable)
    top_p: float = 0.95
    use_cache: bool = True
    seed: Optional[int] = 42
    repetition_penalty: float = 1.0   # 1.0 = off (benchmarks); >1 discourages loops


@dataclass
class TokenEvent:
    index: int                        # 0-based position in the generated text
    token_id: int
    text: str                         # decoded piece for this single token
    elapsed_ms: float                 # time from request start to this token
    step_ms: float                    # time spent producing this token


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float                    # time to first token (includes prefill)
    total_ms: float
    decode_tokens_per_sec: float      # steady-state decode throughput
    overall_tokens_per_sec: float     # generated / total (includes prefill)
    per_token_ms: dict                # summarize() of decode step times
    finish_reason: str                # "length" | "eos"
    use_cache: bool
    precision: str
    model_id: str
    token_events: list = field(default_factory=list)

    def public_dict(self, include_events: bool = False) -> dict:
        data = {
            "text": self.text,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "ttft_ms": round(self.ttft_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "decode_tokens_per_sec": round(self.decode_tokens_per_sec, 2),
            "overall_tokens_per_sec": round(self.overall_tokens_per_sec, 2),
            "per_token_ms": self.per_token_ms,
            "finish_reason": self.finish_reason,
            "use_cache": self.use_cache,
            "precision": self.precision,
            "model_id": self.model_id,
        }
        if include_events:
            data["token_events"] = [vars(e) for e in self.token_events]
        return data


@dataclass
class BatchResult:
    texts: list
    batch_size: int
    prompt_tokens: int
    generated_tokens_per_sequence: int
    ttft_ms: float
    total_ms: float
    aggregate_tokens_per_sec: float   # all sequences combined
    per_sequence_tokens_per_sec: float
    per_step_ms: dict
    precision: str
    model_id: str

    def public_dict(self) -> dict:
        return {
            "texts": self.texts,
            "batch_size": self.batch_size,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens_per_sequence": self.generated_tokens_per_sequence,
            "ttft_ms": round(self.ttft_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "aggregate_tokens_per_sec": round(self.aggregate_tokens_per_sec, 2),
            "per_sequence_tokens_per_sec": round(self.per_sequence_tokens_per_sec, 2),
            "per_step_ms": self.per_step_ms,
            "precision": self.precision,
            "model_id": self.model_id,
        }


def _convert_conv1d_to_linear(module) -> int:
    """Replace GPT-2 style ``Conv1D`` layers with ``nn.Linear`` in-place.

    ``torch.quantization.quantize_dynamic`` only rewrites ``nn.Linear``
    modules. GPT-2-family models store their projections as ``Conv1D``
    (weight shape ``[in, out]`` instead of ``[out, in]``), so without this
    conversion "int8 quantization" would silently do nothing. Returns the
    number of layers converted.
    """
    import torch
    from transformers.pytorch_utils import Conv1D

    converted = 0
    for name, child in list(module.named_children()):
        if isinstance(child, Conv1D):
            in_features, out_features = child.weight.shape
            linear = torch.nn.Linear(in_features, out_features, bias=child.bias is not None)
            with torch.no_grad():
                linear.weight.copy_(child.weight.t().contiguous())
                if child.bias is not None:
                    linear.bias.copy_(child.bias)
            setattr(module, name, linear)
            converted += 1
        else:
            converted += _convert_conv1d_to_linear(child)
    return converted


class InferenceEngine:
    """One loaded model in one precision, with a measured decode loop.

    A single engine serves requests serially (guarded by a lock). That is a
    deliberate, documented simplification: batching is exposed explicitly
    through :meth:`generate_batch` instead of hidden request coalescing.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL, precision: str = "fp32",
                 device: str = "cpu", threads: Optional[int] = None,
                 quantize_lm_head: bool = True):
        # quantize_lm_head=False keeps the vocabulary projection in fp32:
        # slower and larger, but usually much closer to fp32 quality.
        self.quantize_lm_head = quantize_lm_head
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        self.model_id = model_id
        self.precision = precision
        self.device = device
        self.threads = threads
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self.load_ms: Optional[float] = None
        self.rss_before_mb: Optional[float] = None
        self.rss_after_mb: Optional[float] = None
        self.converted_layers = 0
        self.quantized_layers = 0

    # ------------------------------------------------------------------ load
    def load(self) -> "InferenceEngine":
        if self._model is not None:
            return self
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.threads:
            torch.set_num_threads(self.threads)
        self.rss_before_mb = rss_mb()
        start = time.perf_counter()

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        dtype = torch.float16 if self.precision == "fp16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype)
        model.eval()

        if self.precision == "int8":
            # Dynamic (weight-only, activation-quantized-at-runtime) int8.
            # CPU-only in PyTorch; on CUDA this path is not used.
            self.converted_layers = _convert_conv1d_to_linear(model)
            spec = {torch.nn.Linear: torch.quantization.default_dynamic_qconfig}
            if not self.quantize_lm_head and hasattr(model, "lm_head"):
                spec["lm_head"] = None  # keep vocabulary projection in fp32
            model = torch.quantization.quantize_dynamic(model, spec, dtype=torch.qint8)
            self.quantized_layers = sum(
                1 for m in model.modules()
                if m.__class__.__name__ == "LinearPackedParams"
            )

        self._model = model.to(self.device)
        self.load_ms = (time.perf_counter() - start) * 1000.0
        self.rss_after_mb = rss_mb()
        return self

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        self.load()
        params = sum(p.numel() for p in self._model.parameters())
        weight_bytes = self._weight_bytes()
        cfg = self._model.config
        return {
            "model_id": self.model_id,
            "precision": self.precision,
            "device": self.device,
            "parameters": params,
            "parameters_millions": round(params / 1e6, 1),
            "weight_mb": round(weight_bytes / (1024 * 1024), 1),
            "vocab_size": getattr(cfg, "vocab_size", None),
            "n_layer": getattr(cfg, "n_layer", getattr(cfg, "num_hidden_layers", None)),
            "n_embd": getattr(cfg, "n_embd", getattr(cfg, "hidden_size", None)),
            "n_head": getattr(cfg, "n_head", getattr(cfg, "num_attention_heads", None)),
            "context_length": getattr(cfg, "n_positions",
                                      getattr(cfg, "max_position_embeddings", None)),
            "load_ms": round(self.load_ms, 1) if self.load_ms else None,
            "rss_before_mb": self.rss_before_mb,
            "rss_after_mb": self.rss_after_mb,
            "converted_conv1d_layers": self.converted_layers,
            "quantized_linear_layers": self.quantized_layers,
            "quantize_lm_head": self.quantize_lm_head if self.precision == "int8" else None,
            "kv_cache_kb_per_token": round(self.kv_cache_bytes(1) / 1024, 2),
        }

    def _weight_bytes(self) -> int:
        """Bytes held by weights, counting tied tensors once.

        Quantized (packed) int8 weights are not Parameters, so they are
        counted explicitly via each packed module's ``_weight_bias()``.
        """
        total = 0
        seen_ptrs = set()
        for tensor in list(self._model.parameters()) + list(self._model.buffers()):
            if tensor is None or not hasattr(tensor, "numel") or tensor.numel() == 0:
                continue
            ptr = tensor.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            total += tensor.numel() * tensor.element_size()
        for module in self._model.modules():
            if module.__class__.__name__ == "LinearPackedParams":
                weight, bias = module._weight_bias()
                total += weight.numel() * weight.element_size()
                if bias is not None and bias.data_ptr() not in seen_ptrs:
                    total += bias.numel() * bias.element_size()
        return total

    def kv_cache_bytes(self, seq_len: int) -> int:
        """Analytical KV-cache size: 2 (K and V) x layers x hidden x seq x bytes."""
        self.load()
        cfg = self._model.config
        layers = getattr(cfg, "n_layer", getattr(cfg, "num_hidden_layers", 0)) or 0
        hidden = getattr(cfg, "n_embd", getattr(cfg, "hidden_size", 0)) or 0
        # Grouped-query attention (Qwen) caches fewer KV heads than query heads.
        kv_heads = getattr(cfg, "num_key_value_heads", None)
        q_heads = getattr(cfg, "n_head", getattr(cfg, "num_attention_heads", None))
        if kv_heads and q_heads and q_heads:
            hidden = int(hidden * kv_heads / q_heads)
        bytes_per_elem = 2 if self.precision == "fp16" else 4
        return 2 * layers * hidden * seq_len * bytes_per_elem

    # -------------------------------------------------------------- sampling
    def _sample(self, logits, config: GenerationConfig, seen_ids=None):
        import torch

        if config.repetition_penalty and config.repetition_penalty != 1.0 and seen_ids:
            # CTRL-style penalty: divide positive logits / multiply negative
            # logits for tokens that already appeared.
            idx = torch.tensor(sorted(set(seen_ids)), device=logits.device)
            selected = logits[:, idx]
            penalised = torch.where(
                selected > 0,
                selected / config.repetition_penalty,
                selected * config.repetition_penalty,
            )
            logits = logits.clone()
            logits[:, idx] = penalised

        if config.temperature <= 0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        probs = torch.softmax(logits / config.temperature, dim=-1)
        if 0.0 < config.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            keep = cumulative - sorted_probs < config.top_p
            filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
            filtered = filtered / filtered.sum(dim=-1, keepdim=True)
            choice = torch.multinomial(filtered, num_samples=1)
            return torch.gather(sorted_idx, -1, choice)
        return torch.multinomial(probs, num_samples=1)

    # -------------------------------------------------------------- generate
    def stream(self, config: GenerationConfig) -> Iterator[TokenEvent]:
        """Yield tokens one at a time, each stamped with its own timing."""
        self.load()
        import torch

        if config.seed is not None:
            torch.manual_seed(config.seed)
        tokenizer, model = self._tokenizer, self._model
        encoded = tokenizer(config.prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        prompt_tokens = input_ids.shape[1]
        eos_id = tokenizer.eos_token_id

        generated: list[int] = []
        past = None
        start = time.perf_counter()
        last = start
        with torch.no_grad():
            for index in range(config.max_new_tokens):
                if config.use_cache and past is not None:
                    # Decode step: only the newest token goes through the
                    # network; keys/values for the prefix come from cache.
                    step_input = torch.tensor([[generated[-1]]], device=self.device)
                    out = model(input_ids=step_input, past_key_values=past,
                                use_cache=True)
                    past = out.past_key_values
                elif config.use_cache:
                    # Prefill: whole prompt once, building the KV cache.
                    out = model(input_ids=input_ids, use_cache=True)
                    past = out.past_key_values
                else:
                    # No cache: re-run the entire sequence for every token.
                    # Cost per token grows linearly with context length.
                    full = torch.cat(
                        [input_ids,
                         torch.tensor([generated], device=self.device)], dim=1
                    ) if generated else input_ids
                    out = model(input_ids=full, use_cache=False)

                seen = input_ids[0].tolist() + generated
                next_id = int(self._sample(out.logits[:, -1, :], config, seen)[0, 0])
                now = time.perf_counter()
                generated.append(next_id)
                yield TokenEvent(
                    index=index,
                    token_id=next_id,
                    text=tokenizer.decode([next_id]),
                    elapsed_ms=(now - start) * 1000.0,
                    step_ms=(now - last) * 1000.0,
                )
                last = now
                if eos_id is not None and next_id == eos_id:
                    break
        self._last_prompt_tokens = prompt_tokens

    def generate(self, config: GenerationConfig) -> GenerationResult:
        with self._lock:
            events = list(self.stream(config))
        if not events:
            raise RuntimeError("generation produced no tokens")
        text = "".join(e.text for e in events)
        ttft = events[0].elapsed_ms
        total = events[-1].elapsed_ms
        decode_span_s = (total - ttft) / 1000.0
        decode_tps = ((len(events) - 1) / decode_span_s) if decode_span_s > 0 else 0.0
        eos_id = self._tokenizer.eos_token_id
        return GenerationResult(
            text=text,
            prompt_tokens=getattr(self, "_last_prompt_tokens", 0),
            generated_tokens=len(events),
            ttft_ms=ttft,
            total_ms=total,
            decode_tokens_per_sec=decode_tps,
            overall_tokens_per_sec=len(events) / (total / 1000.0) if total else 0.0,
            # Per-token latency excludes the first (prefill) step.
            per_token_ms=summarize([e.step_ms for e in events[1:]] or [events[0].step_ms]),
            finish_reason="eos" if events[-1].token_id == eos_id else "length",
            use_cache=config.use_cache,
            precision=self.precision,
            model_id=self.model_id,
            token_events=events,
        )

    # ----------------------------------------------------------------- batch
    def generate_batch(self, prompts: list[str], max_new_tokens: int = 32,
                       temperature: float = 0.0, seed: Optional[int] = 42) -> BatchResult:
        """Generate for several prompts in lock-step through shared weights.

        Weight reads are amortised across the batch, so aggregate throughput
        rises while per-sequence latency gets worse — the classic serving
        trade-off, measured rather than asserted.
        """
        self.load()
        import torch

        if not prompts:
            raise ValueError("prompts must not be empty")
        if seed is not None:
            torch.manual_seed(seed)
        tokenizer, model = self._tokenizer, self._model
        tokenizer.padding_side = "left"  # so every row's next token is at -1
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(self.device)
        attention = encoded["attention_mask"].to(self.device)
        prompt_tokens = int(attention[0].sum().item())
        cfg = GenerationConfig(prompt="", max_new_tokens=max_new_tokens,
                               temperature=temperature, seed=seed)

        generated: list[list[int]] = [[] for _ in prompts]
        step_times: list[float] = []
        past = None
        start = time.perf_counter()
        last = start
        ttft_ms = 0.0
        with self._lock, torch.no_grad():
            for step in range(max_new_tokens):
                if past is None:
                    out = model(input_ids=input_ids, attention_mask=attention,
                                use_cache=True)
                else:
                    step_input = torch.tensor(
                        [[row[-1]] for row in generated], device=self.device)
                    attention = torch.cat(
                        [attention, torch.ones_like(step_input)], dim=1)
                    out = model(input_ids=step_input, attention_mask=attention,
                                past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_ids = self._sample(out.logits[:, -1, :], cfg).squeeze(1)
                now = time.perf_counter()
                if step == 0:
                    ttft_ms = (now - start) * 1000.0
                step_times.append((now - last) * 1000.0)
                last = now
                for row, token_id in zip(generated, next_ids.tolist()):
                    row.append(int(token_id))
        total_ms = (last - start) * 1000.0
        total_tokens = len(prompts) * max_new_tokens
        return BatchResult(
            texts=[tokenizer.decode(row) for row in generated],
            batch_size=len(prompts),
            prompt_tokens=prompt_tokens,
            generated_tokens_per_sequence=max_new_tokens,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            aggregate_tokens_per_sec=total_tokens / (total_ms / 1000.0),
            per_sequence_tokens_per_sec=max_new_tokens / (total_ms / 1000.0),
            per_step_ms=summarize(step_times[1:] or step_times),
            precision=self.precision,
            model_id=self.model_id,
        )

    # -------------------------------------------------------------- quality
    def perplexity(self, text: str, max_tokens: int = 256) -> float:
        """Perplexity on fixed text — the quality cost of quantization."""
        self.load()
        import torch

        ids = self._tokenizer(text, return_tensors="pt")["input_ids"][:, :max_tokens]
        ids = ids.to(self.device)
        with self._lock, torch.no_grad():
            loss = self._model(input_ids=ids, labels=ids).loss
        return float(torch.exp(loss.float()).item())
