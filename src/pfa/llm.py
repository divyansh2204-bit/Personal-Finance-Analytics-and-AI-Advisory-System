"""Minimal client for a LOCAL Ollama server. This is the only network call the app makes.

Non-local hosts are refused so that transaction-derived data cannot be sent to a remote
service by misconfiguration.
"""
from __future__ import annotations

from urllib.parse import urlparse

import requests

from .config import llm_settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class LLMUnavailable(Exception):
    pass


class OllamaClient:
    def __init__(self, host: str | None = None, model: str | None = None, timeout: float = 90.0):
        cfg = llm_settings()
        self.host = (host or cfg.host).rstrip("/")
        self.model = model or cfg.model
        self.timeout = timeout
        hostname = urlparse(self.host).hostname
        if hostname not in LOCAL_HOSTS:
            raise ValueError(f"Refusing non-local LLM host '{self.host}'. Only a local Ollama server is allowed.")

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            r.raise_for_status()
            names = {m.get("name") for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:
            return False

    def chat(self, system: str, user: str, temperature: float = 0.0, json_mode: bool = False) -> str:
        payload = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "seed": 7, "num_ctx": 8192},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception as exc:
            raise LLMUnavailable(str(exc)) from exc


def get_client() -> OllamaClient | None:
    """Return a client if LLM use is enabled and the local model is reachable, else None."""
    cfg = llm_settings()
    if not cfg.enabled:
        return None
    try:
        c = OllamaClient()
    except ValueError:
        return None
    return c if c.is_available() else None
