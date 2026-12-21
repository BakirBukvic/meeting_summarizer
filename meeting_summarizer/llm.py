"""One place where every LLM call leaves the program.

Call sites build an Ollama-style `/api/generate` payload (model, prompt, images,
format, options, think) and hand it to `generate()`. Which service answers is
decided by configuration, per task:

- provider type "ollama": the payload is posted unchanged to `<base_url>/api/generate`.
- provider type "openai": the payload is translated to `<base_url>/chat/completions`,
  which is what OpenAI, OpenRouter, LM Studio, vLLM, Groq and Ollama's own `/v1`
  endpoint speak.

Either way the caller gets back a dict with the text under "response".
A failing call raises; nothing here retries on another provider or model.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Config
from .llm_tasks import TASKS

log = logging.getLogger(__name__)

_BUILTIN_PROVIDERS: dict[str, dict[str, str]] = {
    "ollama": {"type": "ollama"},
    "openai": {"type": "openai", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY"},
    "openrouter": {"type": "openai", "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY"},
}


class LLMError(httpx.HTTPError):
    """An LLM service answered with an error status. Subclasses httpx.HTTPError so
    call sites that retry on HTTP failures treat it the same as a transport error."""

    def __init__(self, message: str, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass(frozen=True)
class Provider:
    name: str
    kind: str  # "ollama" | "openai"
    base_url: str
    api_key: str = ""
    max_tokens_field: str = "max_tokens"
    # Added to each call's output budget on OpenAI-style endpoints. Call sites size
    # their budget for the answer alone; a reasoning model spends tokens thinking
    # first and would otherwise hit the cap with an empty answer.
    reasoning_tokens: int = 2000


def resolve(cfg: Config, task: str, default_model: str) -> tuple[Provider, str]:
    """Provider and model for `task`. `default_model` is the model the call site
    would use (from the per-task model settings); a `[llm.tasks.<task>]` table
    overrides provider and/or model."""
    if task not in TASKS:
        raise ValueError(f"unknown LLM task {task!r}")
    task_cfg = cfg.llm_tasks.get(task, {})
    name = str(task_cfg.get("provider") or cfg.llm_provider or "ollama").strip()
    model = str(task_cfg.get("model") or default_model).strip()

    spec: dict[str, Any] = dict(_BUILTIN_PROVIDERS.get(name, {}))
    spec.update(cfg.llm_providers.get(name, {}))
    if not spec:
        known = sorted(set(_BUILTIN_PROVIDERS) | set(cfg.llm_providers))
        raise ValueError(f"LLM provider {name!r} is not defined (known: {', '.join(known)})")
    kind = str(spec.get("type", "")).strip().lower()
    if kind not in ("ollama", "openai"):
        raise ValueError(f"LLM provider {name!r}: type must be 'ollama' or 'openai', got {kind!r}")

    # MS_LLM_BASE_URL / MS_LLM_API_KEY apply to the default provider only.
    is_default = name == (cfg.llm_provider or "ollama")
    base_url = str(spec.get("base_url") or "").strip()
    if is_default and cfg.llm_base_url:
        base_url = cfg.llm_base_url
    if not base_url and kind == "ollama":
        base_url = cfg.ollama_url
    if not base_url:
        raise ValueError(f"LLM provider {name!r} has no base_url")

    api_key = str(spec.get("api_key") or "").strip()
    key_env = str(spec.get("api_key_env") or "").strip()
    if not api_key and key_env:
        api_key = os.environ.get(key_env, "").strip()
    if is_default and cfg.llm_api_key:
        api_key = cfg.llm_api_key
    if kind == "openai" and not api_key and not _is_local(base_url):
        where = f"environment variable {key_env}" if key_env else "api_key / api_key_env"
        raise ValueError(f"LLM provider {name!r} needs an API key ({where} is empty)")

    return Provider(
        name=name,
        kind=kind,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        max_tokens_field=str(spec.get("max_tokens_field") or "max_tokens"),
        reasoning_tokens=int(spec.get("reasoning_tokens", 2000)),
    ), model


def _is_local(url: str) -> bool:
    host = httpx.URL(url).host
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def ollama_models(cfg: Config, models_by_task: dict[str, str]) -> set[str]:
    """Models that currently resolve to an Ollama provider — the ones worth
    unloading from VRAM before a local GPU step."""
    out: set[str] = set()
    for task, default_model in models_by_task.items():
        if not default_model:
            continue
        try:
            provider, model = resolve(cfg, task, default_model)
        except ValueError:
            continue
        if provider.kind == "ollama" and model:
            out.add(model)
    return out


def _image_mime(b64: str) -> str:
    if b64.startswith("/9j/"):
        return "image/jpeg"
    if b64.startswith("R0lGOD"):
        return "image/gif"
    if b64.startswith("UklGR"):
        return "image/webp"
    return "image/png"


def _to_chat_payload(payload: dict[str, Any], model: str, provider: Provider) -> dict[str, Any]:
    prompt = payload.get("prompt", "")
    images = payload.get("images") or []
    if images:
        content: Any = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": f"data:{_image_mime(img)};base64,{img}"}}
            for img in images
        ]
    else:
        content = prompt
    messages: list[dict[str, Any]] = []
    if payload.get("system"):
        messages.append({"role": "system", "content": payload["system"]})
    messages.append({"role": "user", "content": content})

    out: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    options = payload.get("options") or {}
    if "temperature" in options:
        out["temperature"] = options["temperature"]
    if "top_p" in options:
        out["top_p"] = options["top_p"]
    if options.get("num_predict"):
        out[provider.max_tokens_field] = int(options["num_predict"]) + max(0, provider.reasoning_tokens)
    if payload.get("format"):
        # "json" or a JSON schema. JSON mode is the form every OpenAI-style server
        # accepts; the prompt states the shape and the caller validates it.
        out["response_format"] = {"type": "json_object"}
    # Ollama-only knobs (num_ctx, num_gpu, keep_alive, think) have no portable
    # equivalent; a hosted model manages its own context window.
    return out


def generate(cfg: Config, task: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Run one completion. Returns a dict with the text under "response".

    Raises LLMError on an error status and httpx errors on transport failure.
    """
    provider, model = resolve(cfg, task, str(payload.get("model") or ""))
    if not model:
        raise ValueError(f"no model configured for LLM task {task!r}")

    if provider.kind == "ollama":
        url = f"{provider.base_url}/api/generate"
        body = dict(payload, model=model)
        headers = {"Authorization": f"Bearer {provider.api_key}"} if provider.api_key else {}
    else:
        url = f"{provider.base_url}/chat/completions"
        body = _to_chat_payload(payload, model, provider)
        headers = {"Authorization": f"Bearer {provider.api_key}"} if provider.api_key else {}

    with httpx.Client(timeout=timeout) as client:
        r = client.post(url, json=body, headers=headers)
    if r.status_code >= 400:
        detail = r.text[:500].strip()
        raise LLMError(
            f"{provider.name} {task} call failed: HTTP {r.status_code} for {url}: {detail}",
            status_code=r.status_code,
            body=detail,
        )
    data = r.json()
    if provider.kind == "ollama":
        return data
    try:
        choice = data["choices"][0]
        text = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"{provider.name} {task} call returned no choices: {str(data)[:300]}") from exc
    if not (text or "").strip() and choice.get("finish_reason") == "length":
        # An empty answer here would be read by callers as "the model had nothing to
        # say" and replaced by a default. It is a configuration problem; say so.
        raise LLMError(
            f"{provider.name} {task} call: model {model!r} used its whole output budget "
            f"({body.get(provider.max_tokens_field)} tokens) without answering; "
            f"raise reasoning_tokens for provider {provider.name!r}"
        )
    return {"response": text or "", "model": data.get("model", model)}
