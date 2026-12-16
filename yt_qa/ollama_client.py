"""Minimal Ollama REST client (optional). Uses plain `requests`, no extra SDK."""
from __future__ import annotations

import requests

from .config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL


class OllamaError(RuntimeError):
    """Any Ollama problem (not running, model missing, timeout, bad response)."""


class OllamaClient:
    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def list_models(self) -> list[str]:
        """Names of locally installed models. Raises OllamaError if unreachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            return sorted(m.get("name", "") for m in resp.json().get("models", []) if m.get("name"))
        except requests.ConnectionError as exc:
            raise OllamaError(
                f"Ollama is not running at {self.base_url}. Start it (open the Ollama app or run 'ollama serve')."
            ) from exc
        except (requests.RequestException, ValueError) as exc:
            raise OllamaError(f"Could not query Ollama ({type(exc).__name__}).") from exc

    def is_available(self) -> bool:
        try:
            self.list_models()
            return True
        except OllamaError:
            return False

    def chat(self, messages: list[dict], temperature: float = 0.1, num_ctx: int = 4096) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except requests.ConnectionError as exc:
            raise OllamaError(
                f"Ollama is not running at {self.base_url}. Start it, or switch to retrieval-only mode."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaError("Ollama timed out. Try a smaller model or fewer passages.") from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama request failed ({type(exc).__name__}).") from exc

        if resp.status_code == 404:
            raise OllamaError(f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
        if resp.status_code != 200:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            content = resp.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaError("Unexpected response format from Ollama.") from exc
        return str(content).strip()
