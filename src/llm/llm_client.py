from __future__ import annotations

import os

import requests
from dotenv import load_dotenv

load_dotenv()


class LLMClient:
    """Client for the vLLM OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int = 300) -> None:
        self.base_url = (base_url or os.environ["VLLM_URL"]).rstrip("/")
        self.timeout = timeout
        self.model = model or self._default_model()

    def _default_model(self) -> str:
        resp = requests.get(f"{self.base_url}/models", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["data"][0]["id"]

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 1024) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                # Qwen3: skip the long "thinking" phase, we only want the answer.
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
