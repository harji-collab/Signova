"""Minimal async client for the local Ollama HTTP API (https://github.com/ollama/ollama/blob/main/docs/api.md).

Uses only documented endpoints:
  GET  /api/tags   - list locally available models (availability check)
  POST /api/chat   - chat completion; `format` accepts a JSON schema for structured output,
                     `stream: false` returns a single JSON object with message.content.

Every structured response is validated with a Pydantic model; anything that fails
validation raises OllamaInvalidResponse so callers fall back to deterministic logic.
"""
from __future__ import annotations

import json
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class OllamaError(RuntimeError):
    code = "LLM_ERROR"


class OllamaUnavailable(OllamaError):
    code = "LLM_UNAVAILABLE"


class OllamaTimeout(OllamaError):
    code = "LLM_TIMEOUT"


class OllamaInvalidResponse(OllamaError):
    code = "LLM_INVALID_RESPONSE"


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_s: float = 30.0, availability_ttl_s: float = 15.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.availability_ttl_s = availability_ttl_s
        self._transport = transport
        self._avail_cache: tuple[float, dict] | None = None

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=self._transport)

    async def status(self, force: bool = False) -> dict[str, Any]:
        """{"reachable": bool, "model_available": bool, "models": [...], "error": str|None}"""
        now = time.monotonic()
        if not force and self._avail_cache and now - self._avail_cache[0] < self.availability_ttl_s:
            return self._avail_cache[1]
        result: dict[str, Any] = {"reachable": False, "model_available": False, "models": [], "error": None,
                                  "model": self.model, "url": self.base_url}
        try:
            async with self._client(timeout=3.0) as c:
                r = await c.get("/api/tags")
                r.raise_for_status()
                names = [m.get("name", "") for m in r.json().get("models", [])]
                result["reachable"] = True
                result["models"] = names
                wanted = self.model if ":" in self.model else f"{self.model}:latest"
                result["model_available"] = self.model in names or wanted in names
                if not result["model_available"]:
                    result["error"] = f"model '{self.model}' not pulled; run: ollama pull {self.model}"
        except (httpx.HTTPError, ValueError) as exc:
            result["error"] = f"Ollama not reachable at {self.base_url}: {type(exc).__name__}"
        self._avail_cache = (now, result)
        return result

    async def chat_json(self, system: str, user: str, schema: type[T], model: str | None = None,
                        temperature: float = 0.0, num_predict: int = 512) -> T:
        payload = {
            "model": model or self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {"temperature": temperature, "num_predict": num_predict, "seed": 7},
        }
        try:
            async with self._client(timeout=self.timeout_s) as c:
                r = await c.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise OllamaTimeout(f"Ollama did not answer within {self.timeout_s}s") from exc
        except httpx.HTTPError as exc:
            self._avail_cache = None
            raise OllamaUnavailable(f"Ollama request failed: {type(exc).__name__}") from exc
        if r.status_code == 404:
            raise OllamaUnavailable(f"model '{payload['model']}' not found in Ollama (run: ollama pull {payload['model']})")
        if r.status_code >= 400:
            raise OllamaError(f"Ollama returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            content = r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaInvalidResponse("unexpected Ollama response shape") from exc
        try:
            return schema.model_validate_json(content)
        except ValidationError as exc:
            # some models wrap JSON in prose; try to extract the first JSON object once
            start, end = content.find("{"), content.rfind("}")
            if start != -1 and end > start:
                try:
                    return schema.model_validate(json.loads(content[start:end + 1]))
                except (ValueError, ValidationError):
                    pass
            raise OllamaInvalidResponse(f"LLM output failed schema validation: {exc.error_count()} errors") from exc
