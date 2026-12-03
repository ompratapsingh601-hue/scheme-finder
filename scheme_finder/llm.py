"""Pluggable LLM clients (stdlib only - no SDK required).

- AnthropicLLM: Claude via the Messages API
- OllamaLLM:    free local models (e.g. llama3.1, qwen2.5) via Ollama
- NoLLM:        offline mode; the app falls back to template answers
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from . import config

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", **headers}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise LLMError(str(exc)) from exc


class NoLLM:
    available = False
    name = "none"

    def complete(self, system: str, user: str, max_tokens: int = 800) -> str:
        raise LLMError("No LLM configured")


class AnthropicLLM:
    available = True

    def __init__(self, api_key: str, model: str):
        self.api_key, self.model, self.name = api_key, model, f"anthropic:{model}"

    def complete(self, system: str, user: str, max_tokens: int = 800) -> str:
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {"model": self.model, "max_tokens": max_tokens, "system": system,
             "messages": [{"role": "user", "content": user}]},
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        )
        try:
            return "".join(b.get("text", "") for b in data["content"])
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected response: {data}") from exc


class OllamaLLM:
    available = True

    def __init__(self, host: str, model: str):
        self.host, self.model, self.name = host.rstrip("/"), model, f"ollama:{model}"

    def complete(self, system: str, user: str, max_tokens: int = 800) -> str:
        data = _post_json(
            f"{self.host}/api/chat",
            {"model": self.model, "stream": False, "options": {"num_predict": max_tokens},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            {}, timeout=120,
        )
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected response: {data}") from exc


def get_llm(provider: str | None = None):
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider == "auto":
        provider = "anthropic" if config.ANTHROPIC_API_KEY else "none"
    if provider == "anthropic":
        if not config.ANTHROPIC_API_KEY:
            log.warning("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is empty; using offline mode.")
            return NoLLM()
        return AnthropicLLM(config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL)
    if provider == "ollama":
        return OllamaLLM(config.OLLAMA_HOST, config.OLLAMA_MODEL)
    return NoLLM()
