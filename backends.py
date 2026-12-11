"""
Model Backends for the Agentic MCP Benchmark (stdlib-only HTTP + Deterministic Baselines).

Supports:
- OllamaBackend: Local open-weights models (e.g., llama3:latest, qwen2.5:7b) via localhost:11434
- OpenAICompatibleBackend: Frontier models or vLLM/OpenRouter endpoints
- SimulatedModelBackend: Reproducible offline simulation for CI/testing (labeled clearly)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class ModelBackend:
    name: str = "base"

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        raise NotImplementedError


class OllamaBackend(ModelBackend):
    """Calls local Ollama server (/api/chat) using pure Python stdlib."""

    def __init__(self, model: str = "llama3:latest", base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self.endpoint = f"{base_url.rstrip('/')}/api/chat"

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 384},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self.endpoint}. Ensure `ollama serve` is running. ({exc})"
            ) from exc
        lat_ms = (time.perf_counter() - t0) * 1000.0
        msg = data.get("message", {}).get("content", "")
        return LLMResponse(
            content=msg,
            prompt_tokens=int(data.get("prompt_eval_count") or max(1, len(str(messages)) // 4)),
            completion_tokens=int(data.get("eval_count") or max(1, len(msg) // 4)),
            latency_ms=lat_ms,
        )


class OpenAICompatibleBackend(ModelBackend):
    """Calls any OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.name = f"openai:{model}"
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 384,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=lat_ms,
        )


class ScriptedTestBackend(ModelBackend):
    """Deterministic scripted backend used strictly in unit tests."""

    def __init__(self, responses: List[str]) -> None:
        self.name = "scripted_test"
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        if self._idx >= len(self._responses):
            reply = json.dumps({"tool": "submit_task_result", "arguments": {"status": "success", "answer": "done"}})
        else:
            reply = self._responses[self._idx]
            self._idx += 1
        return LLMResponse(content=reply, prompt_tokens=120, completion_tokens=35, latency_ms=1.0)
