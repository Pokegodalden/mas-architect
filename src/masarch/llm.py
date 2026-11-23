"""Provider-agnostic LLM access over plain HTTP (no SDK dependencies).

The LLM is only ever asked for *structured JSON* that feeds the deterministic
rules engine, so every recommendation stays explainable and the tool works
fully offline when no provider is configured.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
}

KEY_ENV = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete_json(self, system: str, user: str) -> dict[str, Any]: ...


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return min(30.0, max(0.5, float(retry_after)))
        except ValueError:
            pass
    base = 1.5 * (2 ** attempt)
    return base + random.uniform(0.0, 0.4 * base)


def _post(url: str, payload: dict, headers: dict[str, str], timeout: int = 120, retries: int = 3) -> dict:
    data_bytes = json.dumps(payload).encode()
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=data_bytes, headers={"content-type": "application/json", **headers}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            last_err = LLMError(f"HTTP {e.code} from {url}: {body}")
            if e.code in RETRYABLE_STATUS and attempt + 1 < retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                time.sleep(_retry_delay(attempt, ra))
                continue
            raise last_err from e
        except urllib.error.URLError as e:
            last_err = LLMError(f"Network error calling {url}: {e.reason}")
            if attempt + 1 < retries:
                time.sleep(_retry_delay(attempt))
                continue
            raise last_err from e
    raise last_err or LLMError(f"Failed calling {url}")


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in ``text`` (tolerates code fences / prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise LLMError(f"Model did not return JSON: {text[:200]}")


class _Base:
    provider = ""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("MASARCH_MODEL") or DEFAULT_MODELS[self.provider]
        self.api_key = api_key or next((os.environ[k] for k in KEY_ENV[self.provider] if os.environ.get(k)), None)
        if not self.api_key:
            raise LLMError(f"No API key for {self.provider} (set one of {', '.join(KEY_ENV[self.provider])})")

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"


class AnthropicLLM(_Base):
    provider = "anthropic"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        data = _post(
            f"{base}/v1/messages",
            {"model": self.model, "max_tokens": 4096, "temperature": 0,
             "system": system + "\nRespond with a single JSON object only.",
             "messages": [{"role": "user", "content": user}]},
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return extract_json(text)


class OpenAILLM(_Base):
    provider = "openai"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        data = _post(
            f"{base}/chat/completions",
            {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            {"authorization": f"Bearer {self.api_key}"},
        )
        return extract_json(data["choices"][0]["message"]["content"])


class GeminiLLM(_Base):
    provider = "gemini"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = _post(
            url,
            {"systemInstruction": {"parts": [{"text": system}]},
             "contents": [{"role": "user", "parts": [{"text": user}]}],
             "generationConfig": {"responseMimeType": "application/json", "temperature": 0}},
            {"x-goog-api-key": self.api_key},
        )
        parts = data["candidates"][0]["content"]["parts"]
        return extract_json("".join(p.get("text", "") for p in parts))


class CallableLLM:
    """Wrap any ``(system, user) -> dict|str`` callable (used by tests and embedding hosts)."""

    def __init__(self, fn: Callable[[str, str], Any], name: str = "callable"):
        self.fn, self.name = fn, name

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        out = self.fn(system, user)
        return out if isinstance(out, dict) else extract_json(str(out))


PROVIDERS = {"anthropic": AnthropicLLM, "openai": OpenAILLM, "gemini": GeminiLLM}


def get_llm(provider: str = "auto", model: str | None = None) -> LLM | None:
    """Return an LLM client, or ``None`` for offline mode.

    ``auto`` picks the first provider with an API key in the environment.
    """
    provider = (provider or "auto").lower()
    if provider in ("offline", "none"):
        return None
    if provider == "auto":
        for p, envs in KEY_ENV.items():
            if any(os.environ.get(e) for e in envs):
                return PROVIDERS[p](model)
        return None
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown provider {provider!r}; choose from auto, offline, {', '.join(PROVIDERS)}")
    return PROVIDERS[provider](model)
