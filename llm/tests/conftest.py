import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Добавляем корень репозитория в sys.path, чтобы работали импорты llm_api.*
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """
    TestClient + мок OllamaProvider внутри api.main,
    чтобы тесты не зависели от Ollama.
    """
    # ВАЖНО: поменяй этот импорт, если у тебя другой путь
    from llm.api import main as main_module

    class FakeProvider:
        async def list_models(self) -> list[str]:
            return ["qwen2.5:3b", "qwen2.5:1.5b"]

        async def chat(self, model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
            # простая “заглушка”
            last_user = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    last_user = m.get("content", "")
                    break
            return f"[{model}] {last_user}".strip()

    # Подменяем глобальный provider в api.main
    monkeypatch.setattr(main_module, "provider", FakeProvider())

    return TestClient(main_module.app)