def test_agent_run_returns_structure(client):
    r = client.post("/v1/agent/run", json={"model": "qwen2.5:3b", "goal": "Посчитай 2+2"})
    assert r.status_code == 200

    body = r.json()
    assert body["model"] == "qwen2.5:3b"
    assert body["goal"]
    assert "tool_used" in body
    # final может быть None (если агент не дошёл до FINAL на моках) — это ок для unit-теста
    assert "final" in body