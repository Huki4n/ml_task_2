import logging
import time
from typing import Any

import httpx

from llm.api.observability import get_tracer, observe_llm_metrics, start_span
from llm.api.settings import settings

log = logging.getLogger(__name__)


class OllamaProvider:
    """
    Provider для Ollama (локальный LLM-сервис).
    Совместим с интерфейсом, который ожидает api.main:
      - list_models() -> list[str]
      - chat(model, messages, temperature, max_tokens) -> str
    """

    def __init__(self) -> None:
        self.base_url = settings.ollama_url.rstrip("/")
        # Важно: LLM может отвечать долго на CPU
        self._timeout = httpx.Timeout(connect=30.0, read=1200.0, write=1200.0, pool=1200.0)
        self._client = httpx.AsyncClient(timeout=self._timeout)
        self._tracer = get_tracer("llm.api.provider.ollama")

    async def aclose(self) -> None:
        await self._client.aclose()

    async def list_models(self) -> list[str]:
        """
        Ollama: GET /api/tags
        Response: {"models":[{"name":"qwen2.5:3b", ...}, ...]}
        """
        started = time.perf_counter()
        try:
            r = await self._client.get(f"{self.base_url}/api/tags")
            r.raise_for_status()
            data = r.json()
            models = [m.get("name") for m in data.get("models", []) if m.get("name")]
            return models
        finally:
            dt = time.perf_counter() - started
            log.info("Ollama list_models finished in %.2fs", dt)

    def _messages_to_prompt(self, messages: list[dict[str, Any]]) -> str:
        """
        Преобразуем chat messages в текстовый prompt для /api/generate.
        Это простой формат, но для qwen обычно работает нормально.

        Формат:
          System: ...
          User: ...
          Assistant: ...
          User: ...
          Assistant:
        """
        parts: list[str] = []
        system_chunks: list[str] = []

        for m in messages:
            role = (m.get("role") or "").lower()
            content = (m.get("content") or "").strip()
            if not content:
                continue

            if role == "system":
                system_chunks.append(content)
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(f"{role.capitalize()}: {content}")

        system_prefix = ""
        if system_chunks:
            system_prefix = "System: " + "\n".join(system_chunks) + "\n\n"

        # Подсказываем модели, что пора отвечать:
        prompt = system_prefix + "\n".join(parts) + "\nAssistant:"
        return prompt

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        """
        Делаем chat через Ollama /api/generate (stream=False).
        У Ollama /api/chat тоже есть, но у тебя main ожидает messages,
        а generate проще стабильно.
        """
        prompt = self._messages_to_prompt(messages)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                # num_predict — аналог max tokens у ollama
                "num_predict": int(max_tokens),
            },
        }

        log.info("LLM request started model=%s", model)
        started = time.perf_counter()

        try:
            with start_span(
                "llm.call",
                tracer=self._tracer,
                attributes={
                    "llm.provider": "ollama",
                    "llm.model": model,
                    "llm.prompt_len": len(prompt),
                },
            ) as span:
                r = await self._client.post(f"{self.base_url}/api/generate", json=payload)
                r.raise_for_status()
                data = r.json()
                text = (data.get("response") or "").strip()
                if span is not None:
                    span.set_attribute("http.status_code", r.status_code)
                    span.set_attribute("llm.response_len", len(text))
                return text
        finally:
            dt = time.perf_counter() - started
            response_len = 0
            try:
                response_len = len(text)  # type: ignore[name-defined]
            except Exception:
                response_len = 0
            observe_llm_metrics("ollama", model, dt, len(prompt), response_len)
            log.info("LLM request finished in %.2fs model=%s", dt, model)