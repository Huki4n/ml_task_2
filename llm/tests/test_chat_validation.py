def test_chat_validation_requires_messages(client):
    # messages обязательны и должны быть списком сообщений
    r = client.post("/v1/chat/completions", json={"model": "qwen2.5:3b", "messages": []})
    # В зависимости от схемы может быть 422 (валидация) или 400 (если ты сам проверяешь)
    assert r.status_code in (400, 422)


def test_chat_ok(client):
    payload = {
        "model": "qwen2.5:3b",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.2,
        "max_tokens": 64
    }
    r = client.post("/v1/chat/completions", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "qwen2.5:3b"
    assert "content" in body
    assert "Hello" in body["content"]  # наш мок возвращает эхо
    assert "usage" in body