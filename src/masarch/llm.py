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
import urllib.parse
import urllib.request
from typing import Any, Callable, Protocol

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
    "openrouter": "anthropic/claude-sonnet-4-5",
    "ollama": "qwen3:8b",
    "openai_compat": "gpt-4.1-mini",
}

KEY_ENV = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
}

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_LLM_RESPONSE_BYTES = 2_097_152
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_SECRET_TOKEN_RE = re.compile(r"\b(sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,})\b")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    @property
    def name(self) -> str: ...

    def complete_json(self, system: str, user: str) -> dict[str, Any]: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects on authenticated LLM calls so API keys never leak across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url, code, f"Refusing HTTP {code} redirect on authenticated LLM request", headers, fp
        )


_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _validate_endpoint_url(url: str) -> str:
    if not url or any(ord(c) < 33 or ord(c) == 127 for c in url):
        raise LLMError("Invalid LLM endpoint URL (contains whitespace or control characters)")
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if parsed.username or parsed.password:
        raise LLMError("LLM endpoint URL must not embed userinfo credentials")
    if not host:
        raise LLMError(f"LLM endpoint URL missing hostname: {url!r}")
    if scheme == "https":
        return url
    if scheme == "http" and (host in _LOOPBACK_HOSTS or os.environ.get("MASARCH_ALLOW_INSECURE_HTTP") == "1"):
        return url
    raise LLMError(
        f"Refusing insecure or unsupported URL scheme {scheme!r} for host {host!r} "
        "(use https://, loopback http://localhost, or set MASARCH_ALLOW_INSECURE_HTTP=1)"
    )


def _validate_model_id(model: str) -> str:
    cleaned = model.strip()
    if not _MODEL_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise LLMError(f"Invalid model identifier {model!r}")
    return cleaned


def _redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    out = _SECRET_TOKEN_RE.sub("[REDACTED]", text)
    for sec in extra_secrets or []:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    return out


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return min(30.0, max(0.5, float(retry_after)))
        except ValueError:
            pass
    base = 1.5 * (2 ** attempt)
    return base + random.uniform(0.0, 0.4 * base)


def _post(url: str, payload: dict, headers: dict[str, str], timeout: int = 120, retries: int = 3) -> dict:
    _validate_endpoint_url(url)
    secret_vals = list(headers.values())
    data_bytes = json.dumps(payload).encode()
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=data_bytes, headers={"content-type": "application/json", **headers}, method="POST"
        )
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read(MAX_LLM_RESPONSE_BYTES + 1)
                if len(raw) > MAX_LLM_RESPONSE_BYTES:
                    raise LLMError("LLM response exceeded maximum size limit (2 MiB)")
                parsed = json.loads(raw.decode())
                if not isinstance(parsed, dict):
                    raise LLMError("LLM HTTP response payload was not a JSON object")
                return parsed
        except urllib.error.HTTPError as e:
            body_bytes = e.read(4096) if getattr(e, "fp", None) is not None else b""
            body = _redact_secrets(body_bytes.decode(errors="replace")[:500] or str(e.reason), secret_vals)
            last_err = LLMError(f"HTTP {e.code} from {url}: {body}")
            if e.code in RETRYABLE_STATUS and attempt + 1 < retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                time.sleep(_retry_delay(attempt, ra))
                continue
            raise last_err from e
        except urllib.error.URLError as e:
            reason = _redact_secrets(str(e.reason), secret_vals)
            last_err = LLMError(f"Network error calling {url}: {reason}")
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
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as e:
            raise LLMError(f"Model returned invalid JSON object: {text[:200]}") from e
    raise LLMError(f"Model did not return a JSON object: {text[:200]}")


class _Base:
    provider = ""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        raw_model = model or os.environ.get("MASARCH_MODEL") or DEFAULT_MODELS[self.provider]
        self.model: str = _validate_model_id(raw_model)
        resolved_key = api_key or next((os.environ[k] for k in KEY_ENV[self.provider] if os.environ.get(k)), None)
        if not resolved_key:
            raise LLMError(f"No API key for {self.provider} (set one of {', '.join(KEY_ENV[self.provider])})")
        self.api_key: str = resolved_key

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

    def __init__(self, model: str | None = None, api_key: str | None = None):
        super().__init__(model=model, api_key=api_key)
        if "/" in self.model:
            raise LLMError(f"Invalid Gemini model identifier {self.model!r}")

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        safe_model = urllib.parse.quote(self.model, safe="._-")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent"
        data = _post(
            url,
            {"systemInstruction": {"parts": [{"text": system}]},
             "contents": [{"role": "user", "parts": [{"text": user}]}],
             "generationConfig": {"responseMimeType": "application/json", "temperature": 0}},
            {"x-goog-api-key": self.api_key},
        )
        parts = data["candidates"][0]["content"]["parts"]
        return extract_json("".join(p.get("text", "") for p in parts))


class OpenRouterLLM(_Base):
    provider = "openrouter"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        data = _post(
            f"{base}/chat/completions",
            {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            {"authorization": f"Bearer {self.api_key}"},
        )
        return extract_json(data["choices"][0]["message"]["content"])


class OllamaLLM:
    """Local Ollama OpenAI-compatible client (no API key required)."""

    provider = "ollama"

    def __init__(self, model: str | None = None, base_url: str | None = None):
        raw_model = model or os.environ.get("MASARCH_MODEL") or DEFAULT_MODELS["ollama"]
        self.model: str = _validate_model_id(raw_model)
        raw_base = base_url or os.environ.get("OLLAMA_HOST") or os.environ.get("MASARCH_BASE_URL") or "http://127.0.0.1:11434"
        self.base_url = raw_base.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        data = _post(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system + "\nRespond with JSON only."},
                          {"role": "user", "content": user}]},
            {},
        )
        return extract_json(data["choices"][0]["message"]["content"])


class OpenAICompatLLM:
    """Generic OpenAI-compatible endpoint (vLLM, LiteLLM, LM Studio, Azure/enterprise gateway)."""

    provider = "openai_compat"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        raw_model = model or os.environ.get("MASARCH_MODEL") or DEFAULT_MODELS["openai_compat"]
        self.model: str = _validate_model_id(raw_model)
        self.base_url = (base_url or os.environ.get("MASARCH_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        if not self.base_url:
            raise LLMError("Set MASARCH_BASE_URL (e.g. http://127.0.0.1:8000/v1) for --provider openai_compat")
        self.api_key = api_key or os.environ.get("MASARCH_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""

    @property
    def name(self) -> str:
        return f"openai_compat:{self.model}"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system + "\nRespond with JSON only."},
                          {"role": "user", "content": user}]},
            headers,
        )
        return extract_json(data["choices"][0]["message"]["content"])


class CallableLLM:
    """Wrap any ``(system, user) -> dict|str`` callable (used by tests and embedding hosts)."""

    def __init__(self, fn: Callable[[str, str], Any], name: str = "callable"):
        self.fn, self._name = fn, name

    @property
    def name(self) -> str:
        return self._name

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        out = self.fn(system, user)
        return out if isinstance(out, dict) else extract_json(str(out))


PROVIDERS: dict[str, Callable[[str | None], LLM]] = {
    "anthropic": AnthropicLLM,
    "openai": OpenAILLM,
    "gemini": GeminiLLM,
    "openrouter": OpenRouterLLM,
    "ollama": OllamaLLM,
    "openai_compat": OpenAICompatLLM,
}


def get_llm(provider: str = "auto", model: str | None = None) -> LLM | None:
    """Return an LLM client, or ``None`` for offline mode.

    ``auto`` picks the first provider with an API key (or MASARCH_BASE_URL) in the environment.
    """
    provider = (provider or "auto").lower()
    if provider in ("offline", "none"):
        return None
    if provider == "auto":
        for p, envs in KEY_ENV.items():
            if any(os.environ.get(e) for e in envs):
                return PROVIDERS[p](model)
        if os.environ.get("MASARCH_BASE_URL"):
            return OpenAICompatLLM(model)
        return None
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown provider {provider!r}; choose from auto, offline, {', '.join(PROVIDERS)}")
    return PROVIDERS[provider](model)
