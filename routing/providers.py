"""One small interface over four different LLM backends.

    groq          Groq SDK                      (gpt-oss-20b / 120b)
    cloudflare    Cloudflare Workers AI REST    (available; no project model uses it now)
    hf_inference  Hugging Face Inference Providers (optional alternative)
    hf_local      transformers, run on your GPU (SmolLM2-360M, Qwen2.5-0.5B, Qwen2.5-1.5B)

API keys come from environment variables only; they are never written to disk:
    GROQ_API_KEY, CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN, HF_TOKEN
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from . import config as C


@dataclass
class GenResult:
    text: str
    finish_reason: str            # "stop" or "length"
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    latency_kind: str = "per_request"   # or "amortized_batch" for local batched runs
    returned_model: str = ""
    raw: Any = None


class RateLimited(Exception):
    def __init__(self, retry_after: Optional[float] = None, message: str = ""):
        super().__init__(f"rate limited (retry_after={retry_after}) {message}")
        self.retry_after = retry_after
        self.message = message


class TransientError(Exception):
    """Network blip or 5xx; safe to retry."""


class ProviderError(Exception):
    """Non-retryable failure (bad key, bad model id, ...)."""


def _need_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ProviderError(f"Environment variable {name} is not set.")
    return value


def _retry_after(response) -> Optional[float]:
    try:
        return float(response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None


class Provider:
    name = "base"
    supports_batch = False

    def generate(self, spec: C.ModelSpec, messages: list[dict], max_tokens: int,
                 temperature: float) -> GenResult:
        raise NotImplementedError

    def generate_batch(self, spec, batch_messages, max_tokens, temperature) -> list[GenResult]:
        return [self.generate(spec, m, max_tokens, temperature) for m in batch_messages]


# --------------------------------------------------------------------- Groq
class GroqProvider(Provider):
    name = "groq"

    def __init__(self):
        from groq import Groq

        self.client = Groq(api_key=_need_env("GROQ_API_KEY"), max_retries=0, timeout=120.0)

    def generate(self, spec, messages, max_tokens, temperature):
        from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=spec.api_id, messages=messages, temperature=temperature,
                max_completion_tokens=max_tokens,
            )
        except RateLimitError as error:
            raise RateLimited(_retry_after(getattr(error, "response", None)), str(error)) from error
        except AuthenticationError as error:
            raise ProviderError("Groq rejected the API key.") from error
        except APIConnectionError as error:
            raise TransientError(str(error)) from error
        except APIStatusError as error:
            if error.status_code >= 500:
                raise TransientError(str(error)) from error
            raise ProviderError(f"Groq API error {error.status_code}: {error.message}") from error
        elapsed = time.perf_counter() - start
        choice = response.choices[0]
        usage = response.usage
        return GenResult(
            text=choice.message.content or "",
            finish_reason=choice.finish_reason or "stop",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_seconds=elapsed,
            returned_model=response.model,
            raw=response.model_dump(),
        )


# --------------------------------------------------------------- Cloudflare
class CloudflareProvider(Provider):
    """Workers AI through its OpenAI-compatible REST endpoint (plain `requests`)."""

    name = "cloudflare"

    def __init__(self):
        account = _need_env("CLOUDFLARE_ACCOUNT_ID")
        self.token = _need_env("CLOUDFLARE_API_TOKEN")
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions"

    def generate(self, spec, messages, max_tokens, temperature):
        import requests

        payload = {"model": spec.api_id, "messages": messages,
                   "max_tokens": max_tokens, "temperature": temperature}
        start = time.perf_counter()
        try:
            r = requests.post(self.url, json=payload, timeout=120,
                              headers={"Authorization": f"Bearer {self.token}"})
        except requests.RequestException as error:
            raise TransientError(str(error)) from error
        elapsed = time.perf_counter() - start
        if r.status_code == 429:
            raise RateLimited(_retry_after(r))
        if r.status_code >= 500:
            raise TransientError(f"Cloudflare {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise ProviderError(f"Cloudflare {r.status_code}: {r.text[:300]}")

        data = r.json()
        body = data.get("result", data) if isinstance(data, dict) else data
        if "choices" in body:  # OpenAI-style response
            choice = body["choices"][0]
            text = (choice.get("message") or {}).get("content") or ""
            finish = choice.get("finish_reason") or "stop"
        else:                  # native Workers AI response
            text = body.get("response") or ""
            finish = None
        usage = body.get("usage") or {}
        completion = int(usage.get("completion_tokens", 0))
        if finish is None:
            finish = "length" if completion >= max_tokens else "stop"
        return GenResult(text=text, finish_reason=finish,
                         prompt_tokens=int(usage.get("prompt_tokens", 0)),
                         completion_tokens=completion, latency_seconds=elapsed,
                         returned_model=spec.api_id, raw=data)


# --------------------------------------------------------- HF Inference API
class HFInferenceProvider(Provider):
    """Hugging Face Inference Providers. Only works for models a provider serves."""

    name = "hf_inference"

    def __init__(self):
        from huggingface_hub import InferenceClient

        self.client = InferenceClient(provider=os.environ.get("HF_PROVIDER", "auto"),
                                      api_key=_need_env("HF_TOKEN"))

    def generate(self, spec, messages, max_tokens, temperature):
        start = time.perf_counter()
        try:
            response = self.client.chat_completion(
                messages=messages, model=spec.api_id,
                max_tokens=max_tokens, temperature=temperature)
        except Exception as error:  # huggingface_hub raises several HTTP error types
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status == 429:
                raise RateLimited(_retry_after(error.response)) from error
            if status and status >= 500:
                raise TransientError(str(error)) from error
            raise ProviderError(f"HF Inference error: {error}") from error
        elapsed = time.perf_counter() - start
        choice = response.choices[0]
        usage = response.usage
        return GenResult(
            text=choice.message.content or "", finish_reason=choice.finish_reason or "stop",
            prompt_tokens=getattr(usage, "prompt_tokens", 0),
            completion_tokens=getattr(usage, "completion_tokens", 0),
            latency_seconds=elapsed, returned_model=spec.api_id)


# ---------------------------------------------------------------- local HF
class HFLocalProvider(Provider):
    """Greedy decoding with transformers. Batched; latency is amortised per item."""

    name = "hf_local"
    supports_batch = True

    def __init__(self, batch_size: int = C.LOCAL_BATCH_SIZE):
        self.batch_size = batch_size
        self._loaded: dict[str, tuple] = {}

    def _load(self, model_id: str):
        if model_id in self._loaded:
            return self._loaded[model_id]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except (TypeError, ValueError):  # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        model = model.to(device).eval()
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        eos_ids.add(tokenizer.eos_token_id)
        eos_ids.discard(None)
        self._loaded[model_id] = (tokenizer, model, device, eos_ids)
        return self._loaded[model_id]

    def generate(self, spec, messages, max_tokens, temperature):
        return self.generate_batch(spec, [messages], max_tokens, temperature)[0]

    def generate_batch(self, spec, batch_messages, max_tokens, temperature):
        import torch

        tokenizer, model, device, eos_ids = self._load(spec.api_id)
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in batch_messages]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        # Models with a short context window (e.g. TinyLlama, 2048) cannot fit prompt + full budget.
        # Cap generation to what fits; running out of room counts as truncation ("length").
        context = getattr(model.config, "max_position_embeddings", None) or 10**9
        room = max(16, context - enc["input_ids"].shape[1])
        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=min(max_tokens, room), do_sample=False, repetition_penalty=1.0,
                temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        generated = out[:, enc["input_ids"].shape[1]:]

        results = []
        for i in range(len(batch_messages)):
            ids = generated[i].tolist()
            length, hit_eos = len(ids), False
            for position, token in enumerate(ids):
                if token in eos_ids:
                    length, hit_eos = position + 1, True
                    break
            results.append(GenResult(
                text=tokenizer.decode(ids[:length], skip_special_tokens=True),
                finish_reason="stop" if hit_eos else "length",
                prompt_tokens=int(enc["attention_mask"][i].sum()),
                completion_tokens=length,
                latency_seconds=elapsed / len(batch_messages),
                latency_kind="amortized_batch",
                returned_model=spec.api_id))
        return results


_PROVIDERS = {
    "groq": GroqProvider, "cloudflare": CloudflareProvider,
    "hf_inference": HFInferenceProvider, "hf_local": HFLocalProvider,
}
_INSTANCES: dict[str, Provider] = {}


def get_provider(name: str) -> Provider:
    if name not in _INSTANCES:
        _INSTANCES[name] = _PROVIDERS[name]()
    return _INSTANCES[name]
